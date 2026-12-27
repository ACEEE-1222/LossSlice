"""Compare exact and bounded replay on Gemma with controlled local writeback."""

import argparse
import gc
import json
import math
import socket
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from ..config import Experiment
from ..models.loader import load_sharded_gemma
from ..trainers.gemma_metrics import work_metrics
from ..trainers.moe_learner import train_step
from ..trainers.pack_plan import file_sha, read_plan
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import append_jsonl, git_identity, prepare_output, write_json
from ..trainers.writeback_eval import (
    ARMS,
    audit,
    check_gate,
    export,
    post_tool,
    reset,
    snapshot,
)
from .gemma_strong_baseline import SEED, emit, selected
from .run_gemma_sft import _evaluate

TRAIN = ("exact", "B128", "B32", "B0")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "packs", "eval-panel", "out", "gate"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--phase", choices=["pilot", "bench", "train"], required=True)
    p.add_argument("--arm", choices=TRAIN, default="exact")
    p.add_argument("--alpha", type=float, choices=[1.0, 0.5], required=True)
    p.add_argument("--pilot-evidence", type=Path)
    args = p.parse_args()
    if args.phase != "train" and args.arm != "exact":
        p.error("pilot uses exact, bench runs all six modes")
    args.plan_sha = file_sha(args.packs / "steps.jsonl")
    args.panel_sha = file_sha(args.eval_panel)
    if args.pilot_evidence:
        proof = json.loads(args.pilot_evidence.read_text())
        if not (
            proof["qualified"]
            and proof["alpha"] == args.alpha
            and proof["steps"] > 0
            and proof["packing_sha256"] == args.plan_sha
            and proof["heldout_sha256"] == args.panel_sha
        ):
            p.error("failed or unrelated pilot")
    return args


def make_batch(row, table):
    rows = row["dp_ranks"][dist.get_rank()]["record_indices"]
    return Packed.build([table[i] for i in rows], "cuda")


def benchmark(args, policy, mesh, schedule, table, cfg):
    batches = [(r["step"], make_batch(r, table)) for r in selected(schedule)]
    initial = snapshot(policy)
    for name, strategy in ARMS.items():
        reset(policy, initial)
        policy.train()
        gc.collect()
        torch.cuda.empty_cache()
        opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, fused=True)
        for i, (step, batch) in enumerate(batches):
            torch.cuda.synchronize()
            dist.barrier()
            rec = train_step(policy, batch, mesh, opt, strategy)
            rec.update(work_metrics(rec, batch))
            emit(args.out, phase="timing", arm=name, i=i, step=step, warmup=i < 2, **rec)
        del opt


def evaluate(policy, mesh, panel, args, epoch, steps):
    nm = ["exact"]
    if args.phase == "pilot":
        nm.append("B0")
    elif args.arm != "exact":
        nm.append(args.arm)
    dest = args.out / "boundary" / f"epoch-{epoch}" if args.phase == "train" else None
    start = perf_counter()
    row = {"epoch": epoch, "updates": steps, **_evaluate(policy, panel, mesh)}
    row["post_tool"] = post_tool(policy, mesh, panel, nm, dest)
    row["evaluation_s"] = perf_counter() - start
    if dist.get_rank() == 0:
        append_jsonl(args.out / "eval_curve.jsonl", row)
        print(json.dumps(row), flush=True)
    policy.train()
    return row


def pilot_entry(alpha, nll, first):
    kl = first.get("kl_vs_exact", 0.0)
    return (
        math.isfinite(nll)
        and math.isfinite(kl)
        and kl > 0
        and (alpha == 0.5 or (alpha == 1 and nll < 3.0))
    )


def training(policy, mesh, panel, args, schedule, table, cfg):
    pilot = args.phase == "pilot"
    width = sum(row["epoch"] == 1 for row in schedule)
    limit = min(100, len(schedule)) if pilot else len(schedule)
    entry = evaluate(policy, mesh, panel, args, 0, 0)
    nll = entry["eval_nll"]
    first = entry["post_tool"].get("B0", {}).get("offsets", {}).get("1", {})
    info = dict(
        start_nll=nll,
        alpha=args.alpha,
        steps=0,
        packing_sha256=args.plan_sha,
        heldout_sha256=args.panel_sha,
        first_action=first,
        qualified=False,
        time_in_updates_s=0,
    )
    if pilot and not pilot_entry(args.alpha, nll, first):
        return info
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, fused=True)
    total = 0.0
    rank = dist.get_rank()
    torch.manual_seed(SEED)
    losses = []
    for k, row in enumerate(schedule, 1):
        batch = make_batch(row, table)
        rec = train_step(policy, batch, mesh, opt, ARMS[args.arm])
        rec.update(work_metrics(rec, batch))
        total += rec["t_step_total_s"]
        losses.append(rec["train_loss"])
        if not math.isfinite(losses[-1]):
            raise RuntimeError("non-finite training loss")
        if rank == 0:
            payload = dict(
                **rec, epoch=row["epoch"], step=row["step"], updates=k, time_in_updates_s=total
            )
            append_jsonl(args.out / "step_metrics.jsonl", payload)
            print(json.dumps(payload), flush=True)
        if (pilot and k in (25, 50, limit)) or (not pilot and k % width == 0):
            final = evaluate(policy, mesh, panel, args, k / width if pilot else k // width, k)
        if k == limit:
            break
    info.update(
        steps=k,
        time_in_updates_s=total,
        end_nll=final["eval_nll"],
        first20_loss=sum(losses[:20]) / min(20, k),
        last20_loss=sum(losses[-20:]) / min(20, k),
    )
    if pilot:
        info["qualified"] = final["eval_nll"] < nll and all(map(math.isfinite, losses))
        info["above_direct_entry_criterion_at_end"] = final["eval_nll"] >= 3.0
    else:
        del opt
        policy.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        export(policy, args)
    return info


def main():
    begin = perf_counter()
    args = options()
    proof = check_gate(args.gate, args.alpha)
    cfg = Experiment(
        "sft",
        "gemma4",
        str(args.checkpoint),
        str(args.data),
        str(args.out),
        ["hysparse2"],
        ["full"],
        ["exact"],
        1,
        device="cuda",
        dtype="float32",
        lr=2e-6,
        cp=1,
        ep=1,
        fsdp=True,
        activation_checkpointing=True,
    )
    torch.set_num_threads(2)
    mesh = Parallel.setup(cfg)
    rank = dist.get_rank()
    try:
        if mesh.dp_world != 8:
            raise ValueError("expected 8-rank FSDP2")
        schedule, packing, table = read_plan(args.data, args.packs, 8, rank)
        if not schedule:
            raise ValueError("empty packing plan")
        ok = [file_sha(args.data) == packing["source_sha256"] if rank == 0 else None]
        dist.broadcast_object_list(ok, src=0)
        if not ok[0]:
            raise ValueError("source mismatch")
        rows = json.loads(args.eval_panel.read_text())
        if not rows or len(rows) % mesh.dp_world:
            raise ValueError("held-out examples must divide evenly across ranks")
        panel = rows[rank :: mesh.dp_world]
        manifest = dict(
            **git_identity(),
            host=socket.gethostname(),
            phase=args.phase,
            arm=args.arm,
            alpha=args.alpha,
            architecture="controlled local-writeback Gemma-4-E4B-it",
            gpus=8,
            fsdp=2,
            seed=SEED,
            lr=cfg.lr,
            packing_plan=packing,
            packing_sha256=args.plan_sha,
            heldout_sha256=args.panel_sha,
            gate_sha256=file_sha(args.gate),
            pilot_sha256=file_sha(args.pilot_evidence) if args.pilot_evidence else None,
            measurement="FSDP2, BF16 compute, FP32 master and reduce, AdamW fused",
        )
        prepare_output(args.out, {"run_manifest.json": manifest, "parity_gate.json": proof})
        torch.manual_seed(SEED)
        policy = load_sharded_gemma(cfg, mesh, writeback=args.alpha)
        if (
            list(policy.adapter.radii) != proof["radii"]
            or policy.adapter.anchor_id != 22
            or policy.adapter.boundary != 24
            or any(p.dtype != torch.float32 for p in policy.parameters())
        ):
            raise ValueError("unexpected controlled architecture")
        audit(policy, mesh, make_batch(schedule[0], table), args.out)
        if args.phase == "bench":
            benchmark(args, policy, mesh, schedule, table, cfg)
            info = dict(steps=26 * len(ARMS))
        else:
            info = training(policy, mesh, panel, args, schedule, table, cfg)
        if rank == 0:
            info.update(
                total_wall_s=perf_counter() - begin,
                stopped_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            write_json(args.out / "completion.json", info)
            print(json.dumps(info), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

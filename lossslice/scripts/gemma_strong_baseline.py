"""Same-host, matched 8x32K OpenResearcher updates on native Gemma-4-E4B-it."""

import argparse
import gc
import json
import socket
import time
from pathlib import Path

import torch
import torch.distributed as dist
import transformers

from ..config import Experiment
from ..models.loader import load_sharded_gemma
from ..ops.gradient_reduce import local_tensor
from ..planner.dependency import reader_plan
from ..trainers.moe_learner import Strategy, train_step
from ..trainers.pack_plan import read_plan
from ..trainers.runtime import Packed, Parallel

ARMS = ("full", "suffix", "tight_span", "exact")
SEED = 20261205


def tail(row):
    """Move the same number of next-token labels to this document's tail."""
    ids = row["input_ids"]
    count = sum(v != -100 for v in row["labels"][1:])
    start = len(ids) - count
    return {"input_ids": ids, "labels": [-100] * start + ids[start:]}


def emit(out, **values):
    if dist.get_rank() == 0:
        line = json.dumps(dict(wall_time=time.time(), **values), allow_nan=False)
        with (out / "steps.jsonl").open("a") as sink:
            print(line, file=sink)
        print(line, flush=True)


def selected(schedule):
    groups = [
        g for g in schedule if g["epoch"] == 1 and all(r["tokens"] == 32768 for r in g["dp_ranks"])
    ]
    if len(groups) < 26:
        raise ValueError("not enough full global batches")
    return groups[:26]


def prepare(groups, table, rank, control):
    result = []
    for group in groups:
        rows = [table[i] for i in group["dp_ranks"][rank]["record_indices"]]
        batch = Packed.build([tail(r) for r in rows] if control else rows, "cuda")
        sizes = [len(reader_plan(batch.targets, batch.offsets, (0,), mode=m).rows[0]) for m in ARMS]
        if sizes[3] != group["dp_ranks"][rank]["targets"] or sizes[0] != 32768:
            raise ValueError("rank-level shape mismatch")
        if control and sizes[2] != sizes[3]:
            raise ValueError("unexpected gap in the negative control")
        result.append((group["step"], batch, sizes))
    local = torch.tensor([r[2] for r in result], device="cuda")
    counts = [torch.empty_like(local) for _ in range(8)]
    dist.all_gather(counts, local)
    all_sizes = torch.stack(counts, dim=1).tolist()
    return [(s, b, sizes) for (s, b, _), sizes in zip(result, all_sizes, strict=True)]


@torch.no_grad()
def compare(model, reference):
    """Sum squared errors over all disjoint DP shards before clipping."""
    sums = torch.zeros(3, device="cuda", dtype=torch.float64)
    elements = checked = 0
    for name, param in model.named_parameters():
        if param.grad is None:
            raise ValueError(f"missing gradient: {name}")
        grad = local_tensor(param.grad).detach()
        if reference is None:
            continue
        checked += 1
        elements += grad.numel()
        base = reference[name].view(-1)
        for i, chunk in enumerate(grad.reshape(-1).split(2**22)):
            start = i * 2**22
            ref = base[start : start + chunk.numel()].to(grad.device, dtype=torch.float64)
            diff = chunk.double() - ref
            sums[0] += diff.square().sum()
            sums[1] += ref.square().sum()
    if reference is None:
        return {
            n: local_tensor(p.grad).detach().contiguous().cpu() for n, p in model.named_parameters()
        }
    sums[2] = elements
    dist.all_reduce(sums)
    err, scale, total = sums.tolist()
    if total != sum(p.numel() for p in model.parameters()) or not scale:
        raise ValueError("gradient coverage or reference norm invalid")
    return dict(
        rel_l2_grad_diff=(err / scale) ** 0.5,
        tensors_checked=checked,
        elements=int(total),
        full_norm=scale**0.5,
        diff_norm=err**0.5,
    )


def parity(
    policy, mesh, first, out, names=("full", "full_repeat", "suffix", "tight_span", "exact")
):
    s, batch, sizes = first
    reference = None
    for name in names:
        torch.manual_seed(SEED)
        policy.zero_grad(set_to_none=True)
        strategy = Strategy("full" if name == "full_repeat" else name)
        scores = strategy.evaluate(policy, batch, mesh)
        loss = -scores.sum() * (8 / sum(v[3] for v in sizes))
        loss.backward()
        mesh.reduce_gradients(policy)
        value = mesh.mean_metrics(loss).item()
        backend = policy.adapter.core.config._attn_implementation
        if backend != "lossslice_gemma_spans":
            raise RuntimeError(f"unexpected attention backend {backend}")
        result = compare(policy, reference)
        if reference is None:
            reference = result
            base = value
            emit(out, phase="reference", step=s, loss=value, backend=backend)
        else:
            emit(
                out,
                phase="parity",
                step=s,
                arm=name,
                loss=value,
                abs_loss_diff=abs(value - base),
                **result,
            )
        del scores, loss
    policy.zero_grad(set_to_none=True)


def updates(policy, mesh, initial, batches, phase, mode, out, lr):
    policy.zero_grad(set_to_none=True)
    with torch.no_grad():
        for name, p in policy.named_parameters():
            local_tensor(p).copy_(initial[name])
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, fused=True)
    gc.collect()
    torch.cuda.empty_cache()
    for i, (step, batch, sizes) in enumerate(batches):
        torch.cuda.synchronize()
        dist.barrier()
        stats = train_step(policy, batch, mesh, opt, Strategy(mode))
        totals = dict(zip(ARMS, map(sum, zip(*sizes, strict=True)), strict=True))
        if totals["exact"] != stats["global_target_tokens"]:
            raise RuntimeError("unexpected number of labels")
        emit(
            out,
            phase=phase,
            arm=mode,
            i=i,
            step=step,
            warmup=i < 2,
            rows=totals,
            rank_rows=sizes,
            active=totals[mode] / totals["full"],
            gap=totals["tight_span"] - totals["exact"],
            **{k: v for k, v in stats.items() if k not in {"active_ratio", "active_rows"}},
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "packs", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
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
            raise ValueError("need one 8-way FSDP group")
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        emit(
            args.out,
            phase="start",
            host=socket.gethostname(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            seed=SEED,
            lr=cfg.lr,
        )
        schedule, _, table = read_plan(args.data, args.packs, 8, rank)
        groups = selected(schedule)
        main_batches = prepare(groups, table, rank, False)
        controls = prepare(groups[:7], table, rank, True)
        del table
        emit(args.out, phase="ready", plan_steps=[g["step"] for g in groups])
        torch.manual_seed(SEED)
        policy = load_sharded_gemma(cfg, mesh)
        policy.train()
        if policy.adapter.radii != (0,) * 18 or any(
            p.dtype != torch.float32 for p in policy.parameters()
        ):
            raise ValueError("expected 18 read-only KV layers and FP32 master weights")
        initial = {n: local_tensor(p).detach().cpu() for n, p in policy.named_parameters()}
        emit(args.out, phase="loaded", tensors=len(initial))
        parity(policy, mesh, main_batches[0], args.out)
        for phase, batches in (("real", main_batches), ("tail", controls)):
            for mode in ARMS:
                updates(policy, mesh, initial, batches, phase, mode, args.out, cfg.lr)
        emit(args.out, phase="finished")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

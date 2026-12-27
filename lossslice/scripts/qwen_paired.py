"""Class-II taper and tied-depth comparisons on 8 CP=EP ranks."""

import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from ..config import Experiment
from ..models.depth import set_passes
from ..models.loader import load_sharded_checkpoint
from ..ops.gradient_reduce import local_tensor
from ..trainers.benchmark_data import read_records
from ..trainers.pack_plan import file_sha
from ..trainers.paired_replay import SEED, TIMING, parity, update_group
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import git_identity, write_json

LENGTHS = {"swe32": 32768, "search32": 32768, "search64": 65536}
FAMILIES = {"ro": "hysparse2", "local": "deepseek_v41"}


def cases(kind):
    if kind == "pareto":
        return {"local-p1r1": list(TIMING)}
    if kind == "saturation":
        # Reverse the order at the second budget to expose order sensitivity.
        return {"local-p1r1": ["B128", "Reuse128", "Flat128", "Flat512", "Reuse512", "B512"]}
    if kind == "matched":
        return {"local-p1r1": ["Exact", "FlatCone"]}
    groups = {}
    for p, r in [(1, 1), (2, 1), (1, 2), (3, 1), (1, 3)]:
        groups[f"ro-p{p}r{r}"] = ["Full", "TightSpan", "Exact"]
        if p == 1:
            groups[f"local-p1r{r}"] = ["Full", "Exact", "B128"]
    return groups


def select(path, cohort):
    length = LENGTHS[cohort]
    root = "code" if cohort == "swe32" else "search"
    path = path / root / str(length) / "records.jsonl.gz"
    rows = sorted(
        read_records(path),
        key=lambda row: (
            abs(len(row["input_ids"]) - length),
            str(row.get("trajectory_id", row.get("instance_id"))),
        ),
    )
    if len(rows) < 7 or any(abs(len(x["input_ids"]) / length - 1) > 0.1 for x in rows[:7]):
        raise ValueError("incomplete matched 7-batch panel")
    return rows[:7], file_sha(path)


def verify(path, key):
    fam, pair = key.split("-")
    family = FAMILIES[fam]
    p, r = int(pair[1]), int(pair[3])
    (row,) = [
        v
        for v in json.loads(path.read_text())
        if (v["family"], v["producer"], v["reader"]) == (family, p, r)
    ]
    for metrics in row["comparisons"].values():
        if (
            not metrics["abs_loss_diff"] < 1e-5
            or not metrics["rel_l2_grad_diff"] < 2e-4
            or metrics["missing_gradients"]
        ):
            raise ValueError(f"CPU FP32 parity failure: {key}")
    return family, p, r


def config(args):
    return Experiment(
        "sft",
        "qwen3_moe",
        str(args.checkpoint),
        str(args.data),
        str(args.out),
        ["deepseek_v41"],
        ["balanced"],
        ["exact"],
        1,
        device="cuda",
        dtype="float32",
        lr=2e-6,
        cp=8,
        ep=8,
        fsdp=True,
        activation_checkpointing=True,
        parallel_hook="lossslice.ops.experts:shard_experts",
    )


def load(cfg, family, mesh):
    if mesh.dp_world != 1 or mesh.cp_world != 8:
        raise ValueError("CP8 EP8 DP1 required")
    torch.manual_seed(SEED)
    model, _ = load_sharded_checkpoint(
        cfg, family, mesh, dtype=torch.float32, forward_dtype=torch.bfloat16
    )
    model.train()
    assert model.adapter.boundary == 24
    initial = {n: local_tensor(p).detach().cpu() for n, p in model.named_parameters()}
    return model, initial


def execute(args, cfg, key, strategies, mesh, *, selector=select):
    """One physical backbone per launch. A fresh optimizer and snapshot per group."""
    start = perf_counter()
    family, p, r = verify(args.gate, key)
    model, initial = load(cfg, family, mesh)
    set_passes(model.adapter, p, r)
    if args.kind == "matched" and sum(model.adapter.radii) != TIMING["FlatCone"].radius:
        raise ValueError("entry mismatch")
    for cohort in args.cohorts:
        out = args.out / (key + "-" + cohort)
        rows, sha = selector(args.data, cohort)
        batches = [Packed.build([v], "cuda") for v in rows]
        if mesh.cp_rank == 0:
            out.mkdir(parents=True, exist_ok=False)
            manifest = dict(
                **git_identity(),
                seed=SEED,
                host=socket.gethostname(),
                lr=cfg.lr,
                family=family,
                cp=8,
                ep=8,
                dp=1,
                producer=p,
                reader=r,
                cohort=cohort,
                producer_layers=24 * p,
                reader_layers=24 * r,
                radius=model.adapter.radii,
                optimizer="FP32 master and reduction, CompactAdamW BF16 moments",
                keys=[v.get("qid", v.get("instance_id")) for v in rows],
                lengths=[len(batch.ids) for batch in batches],
                sampler=selector.__name__,
                data_sha256=sha,
                arms=strategies,
                gate_sha256=file_sha(args.gate),
            )
            write_json(out / "manifest.json", manifest)
        dist.barrier()
        with torch.no_grad():
            for name, par in model.named_parameters():
                local_tensor(par).copy_(initial[name])
        parity(model, mesh, batches[0], strategies, out / "parity.jsonl")
        update_group(model, mesh, initial, cfg.lr, strategies, batches, out)
        if mesh.cp_rank == 0:
            write_json(out / "done.json", dict(elapsed_since_load_s=perf_counter() - start))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out", "gate"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--kind", choices=["pareto", "depth", "matched", "saturation"], required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--cohorts", choices=list(LENGTHS), nargs="+", default=list(LENGTHS))
    args = ap.parse_args()
    if args.kind == "matched":
        from ..trainers.moe_learner import Strategy

        TIMING["FlatCone"] = Strategy("flat", True, 24 * 127)
    if args.kind == "saturation":
        from ..trainers.moe_learner import Strategy

        checks = json.loads(args.gate.read_text())
        proofs = [
            x for x in checks if (x["family"], x["producer"], x["reader"]) == ("deepseek_v41", 1, 1)
        ]
        for radius in (128, 512):
            if len(proofs) != 1 or f"Reuse{radius}" not in proofs[0]["comparisons"]:
                raise ValueError("missing saturated plan gate")
            TIMING[f"Reuse{radius}"] = Strategy("saturated", True, radius)
    grid = cases(args.kind)
    torch.set_num_threads(3)
    cfg = config(args)
    mesh = Parallel.setup(cfg)
    try:
        execute(args, cfg, args.case, grid[args.case], mesh)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Matched native Gemma loop timings, one physical weight set and one batch order."""

import argparse
import json
import socket
from pathlib import Path

import torch
import torch.distributed as dist
import transformers

from ..config import Experiment
from ..models.depth import set_passes
from ..models.loader import load_sharded_gemma
from ..ops.gradient_reduce import local_tensor
from ..trainers.pack_plan import file_sha, read_plan
from ..trainers.runtime import Parallel
from ..trainers.telemetry import git_identity
from .gemma_strong_baseline import SEED, emit, parity, prepare, selected, updates
from .run_gemma_sft import _parity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "packs", "gate", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--depth-gate", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", default=["p1r1", "p2r1", "p1r2", "p3r1", "p1r3"])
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
    _parity(args.gate)
    proof = json.loads(args.depth_gate.read_text())
    for row in proof:
        for item in row["comparisons"].values():
            assert item["abs_loss_diff"] < 1e-5 and item["rel_l2_grad_diff"] < 2e-4
            assert item["missing_gradients"] == 0
    torch.set_num_threads(2)
    mesh = Parallel.setup(cfg)
    rank = dist.get_rank()
    try:
        if mesh.dp_world != 8:
            raise RuntimeError("require one eight-card host")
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
            **git_identity(),
        )
        schedule, packing, table = read_plan(args.data, args.packs, 8, rank)
        groups = selected(schedule)[:12]
        batches = prepare(groups, table, rank, False)
        del table
        emit(
            args.out,
            phase="ready",
            plan_steps=[g["step"] for g in groups],
            packing_sha256=file_sha(args.packs / "steps.jsonl"),
            data=packing["source_sha256"],
            gate_sha256=file_sha(args.gate),
            shape=[8, 32768],
            depth_gate_sha256=file_sha(args.depth_gate),
        )
        torch.manual_seed(SEED)
        policy = load_sharded_gemma(cfg, mesh)
        policy.train()
        if policy.adapter.radii != (0,) * 18:
            raise ValueError("unexpected native reader")
        initial = {n: local_tensor(p).detach().cpu() for n, p in policy.named_parameters()}
        if len(initial) != 623 or any(p.dtype != torch.float32 for p in policy.parameters()):
            raise RuntimeError("check master weights")
        for case in args.cases:
            p, r = int(case[1]), int(case[3])
            if not any(
                (v["producer"], v["reader"], v["family"]) == (p, r, "gemma4") for v in proof
            ):
                raise ValueError("no gate for this loop configuration")
            dest = args.out / case
            if rank == 0:
                dest.mkdir()
            dist.barrier()
            set_passes(policy.adapter, p, r)
            torch.cuda.empty_cache()
            with torch.no_grad():
                for name, param in policy.named_parameters():
                    local_tensor(param).copy_(initial[name])
            emit(
                dest,
                phase="configuration",
                producer_passes=p,
                reader_passes=r,
                radius=0,
                Lp=24 * p,
                Lr=18 * r,
                physical_layers=42,
            )
            parity(policy, mesh, batches[0], dest, ("full", "full_repeat", "tight_span", "exact"))
            for mode in ("full", "tight_span", "exact"):
                updates(policy, mesh, initial, batches, "loop", mode, dest, cfg.lr)
            emit(args.out, phase="complete", case=case)
        emit(args.out, phase="finished")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

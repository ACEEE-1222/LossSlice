"""Run a paired shared-prefix × consumer-slicing grid on controlled packed tokens."""

import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from ..config import Experiment
from ..trainers.moe_learner import Strategy, train_step
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import append_jsonl, git_identity, prepare_output
from .run_moe import ARCHITECTURES, _model, verified_gate

ARMS = ("Full", "SharePrefix", "LossSlice", "Joint")


def _model_options(optimizer: str) -> argparse.Namespace:
    return argparse.Namespace(
        optimizer=optimizer,
        dense_mlp_tile_rows=0,
        non_expert_world_shard=False,
        decoder_checkpoint_layers=1,
    )


def _panels(path: Path) -> tuple[dict, list[list[dict]], int]:
    catalog = json.loads((path / "manifest.json").read_text())
    groups = []
    prefix_lengths = set()
    for entry in catalog["groups"]:
        ident = entry["repeat"]
        with gzip.open(path / f"pack-{ident}.json.gz", "rt") as stream:
            rows = json.load(stream)
        width = entry["shared_prefix_tokens"]
        expected = rows[0]["input_ids"][:width]
        expected_hash = hashlib.sha256(json.dumps(expected, separators=(",", ":")).encode())
        if expected_hash.hexdigest() != entry["prefix_sha256"]:
            raise ValueError("controlled prefix differs from the pinned input")
        if (
            len(rows) != max(entry["group_sizes"])
            or [r["instance_id"] for r in rows] != entry["source_ids"]
            or any(
                r["input_ids"][:width] != expected
                or len(r["input_ids"]) != entry["sequence_length"]
                for r in rows
            )
        ):
            raise ValueError("packed inputs do not match the pinned prefix panel")
        prefix_lengths.add(width)
        groups.append(rows)
    (prefix,) = prefix_lengths
    return catalog, groups, prefix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    for name in ("panel", "gate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--family", choices=tuple(ARCHITECTURES), default="deepseek_v41")
    parser.add_argument("--groups", nargs="+", type=int, choices=(4, 8, 16), default=(4, 8, 16))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument(
        "--optimizer", choices=("compact-gpu", "compact-cpu"), default="compact-gpu"
    )
    args = parser.parse_args()
    cfg = Experiment(
        "sft",
        "qwen3_moe",
        args.checkpoint,
        str(args.panel),
        str(args.out),
        [args.family],
        ["full"],
        ["exact"],
        args.repeat,
        lr=2e-6,
        device="cuda",
        dtype="float32",
        cp=8,
        ep=8,
        fsdp=True,
        activation_checkpointing=True,
        parallel_hook="lossslice.ops.experts:shard_experts",
    )
    torch.set_num_threads(4)
    parallel = Parallel.setup(cfg)
    rank = dist.get_rank()
    try:
        if parallel.dp_world != 1:
            raise ValueError("the prefix grid uses one CP8 replica")
        protocol, panels, prefix = _panels(args.panel)
        proof = verified_gate(args.gate, args.family)
        strategies = {
            "Full": Strategy("full"),
            "SharePrefix": Strategy("full", prefix=prefix),
            "LossSlice": Strategy("exact", True),
            "Joint": Strategy("exact", True, prefix=prefix),
        }
        for name in args.arms:
            strategy = strategies[name]
            output = args.out / name
            manifest = {
                **git_identity(),
                "model_path": args.checkpoint,
                "arm": name,
                "architecture": ARCHITECTURES[args.family],
                "group_sizes": args.groups,
                "cp": 8,
                "ep": 8,
                "optimizer": (
                    "GPU compact BF16 moments"
                    if args.optimizer == "compact-gpu"
                    else "CPU compact BF16 moments and FP32 master weights"
                ),
                "lr": cfg.lr,
                "dtype": "BF16 compute, FP32 master and reduce",
            }
            prepare_output(
                output,
                {
                    "run_manifest.json": manifest,
                    "dataset_stats.json": protocol,
                    "parity_gate.json": proof,
                },
            )
            policy, opt, _ = _model(cfg, args.family, parallel, _model_options(args.optimizer))
            policy.train()
            wall = tokens = 0
            for group in args.groups:
                for index, panel in enumerate(panels[: args.repeat]):
                    batch = Packed.build(panel[:group], "cuda")
                    values = train_step(policy, batch, parallel, opt, strategy)
                    wall += values["t_step_total_s"]
                    tokens += values["global_tokens"]
                    row = {
                        **values,
                        "group_size": group,
                        "repeat": index,
                        "shared_prefix_tokens": prefix,
                        "reused_prefix_tokens": strategy.prefix * (group - 1),
                        "logical_sequence_len": len(batch.ids) // group,
                        "cumulative_wall_s": wall,
                        "cumulative_tokens": tokens,
                    }
                    if rank == 0:
                        append_jsonl(output / "step_metrics.jsonl", row)
                        print(json.dumps({"arm": name, **row}), flush=True)
            del policy, opt
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

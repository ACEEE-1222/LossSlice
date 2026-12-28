"""Measure SFT convergence and frozen GRPO drift of bounded decoder replay."""

import argparse
import gc
import gzip
import json
from pathlib import Path

import torch
import torch.distributed as dist

from ..config import Experiment
from ..trainers.benchmark_data import read_records, token_advantage
from ..trainers.moe_learner import Strategy, score_frozen, train_step
from ..trainers.replay_drift import compare_and_update, replay_buckets
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import append_jsonl, git_identity, prepare_output, write_json
from .run_moe import STRATEGIES, _heldout, _model, verified_gate

FAMILY = "deepseek_v41"
REPLAY = {name: STRATEGIES[name] for name in ("Exact", "B256", "B128", "B0")}


def _model_options(optimizer: str = "compact-gpu") -> argparse.Namespace:
    return argparse.Namespace(
        optimizer=optimizer,
        dense_mlp_tile_rows=0,
        non_expert_world_shard=False,
        decoder_checkpoint_layers=1,
    )


def _supervised(path: Path) -> tuple[list[dict], list[dict]]:
    candidates = [row for row in read_records(path) if 29492 <= len(row["input_ids"]) <= 36044]
    candidates.sort(key=lambda row: (row["instance_id"], len(row["input_ids"])))
    unique = {}
    for row in candidates:
        unique.setdefault(row["instance_id"], row)
    if len(unique) <= 8:
        raise ValueError("the 32K training cohort needs eight disjoint held-out tasks")
    holdout = set(list(unique)[:: len(unique) // 8][:8])
    return [r for r in candidates if r["instance_id"] not in holdout], [
        row for key, row in unique.items() if key in holdout
    ]


def _sft(
    out: Path,
    cfg: Experiment,
    parallel: Parallel,
    strategy: Strategy,
    name: str,
    training: list[dict],
    heldout: list[Packed],
    boundary: Packed,
    steps: int,
) -> None:
    policy, optimizer, _ = _model(cfg, FAMILY, parallel, _model_options("compact-gpu"))
    chief = dist.get_rank() == 0
    wall = tokens = 0
    for i in range(steps + 1):
        if i % 10 == 0 or i == steps:
            nll = sum(_heldout(policy, batch, parallel) * len(batch.targets) for batch in heldout)
            nll /= sum(len(batch.targets) for batch in heldout)
            if chief:
                append_jsonl(
                    out / name / "eval_curve.jsonl",
                    {
                        "step": i,
                        "eval_nll": nll,
                        "time_in_updates_s": wall,
                    },
                )
            if name == "Exact" and i in (0, steps):
                report = replay_buckets(policy, boundary, parallel, REPLAY)
                if chief:
                    for label, buckets in report.items():
                        path = out / label / "boundary_probe.json"
                        earlier = json.loads(path.read_text()) if path.is_file() else []
                        write_json(path, [*earlier, {"exact_updates": i, "buckets": buckets}])
        if i == steps:
            break
        policy.train()
        batch = Packed.build([training[i % len(training)]], "cuda")
        row = train_step(policy, batch, parallel, optimizer, strategy)
        wall += row["t_step_total_s"]
        tokens += row["global_tokens"]
        if chief:
            payload = {**row, "step": i + 1, "cumulative_wall_s": wall, "cumulative_tokens": tokens}
            append_jsonl(out / name / "step_metrics.jsonl", payload)
            print(json.dumps({"arm": name, **payload}), flush=True)


def _rollout(
    out: Path,
    cfg: Experiment,
    parallel: Parallel,
    pairs: list[list[dict]],
    steps: int,
) -> None:
    policy, optimizer, _ = _model(cfg, FAMILY, parallel, _model_options("compact-gpu"))
    policy.eval()
    batches = [Packed.build(pair, "cuda") for pair in pairs[:2]]
    fixed = [
        score_frozen(
            policy, batch, parallel, REPLAY["Exact"], token_advantage(batch), exact_reference=True
        )
        for batch in batches
    ]
    for i in range(steps):
        j = i % len(batches)
        report = compare_and_update(policy, batches[j], parallel, optimizer, fixed[j], REPLAY)
        if dist.get_rank() == 0:
            prompt = batches[j].samples[0]["frozen_prompt_id"]
            for name, row in report.items():
                append_jsonl(
                    out / name / "frozen_policy_drift.jsonl",
                    {
                        **row,
                        "exact_updates": i,
                        "fixed_prompt": prompt,
                        "exact_reference": True,
                    },
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    for name in ("data", "data-stats", "panel", "gate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--frozen-steps", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1 or args.frozen_steps < 0:
        parser.error("invalid convergence or frozen step count")
    cfg = Experiment(
        "sft",
        "qwen3_moe",
        args.checkpoint,
        str(args.data),
        str(args.out),
        [FAMILY],
        ["balanced"],
        ["exact"],
        args.steps,
        device="cuda",
        dtype="float32",
        lr=2e-6,
        cp=8,
        ep=8,
        fsdp=True,
        activation_checkpointing=True,
        parallel_hook="lossslice.ops.experts:shard_experts",
    )
    torch.set_num_threads(4)
    parallel = Parallel.setup(cfg)
    try:
        if parallel.dp_world != 1:
            raise ValueError("replay comparison requires a single CP8 replica")
        source = json.loads(args.data_stats.read_text())
        metadata = json.loads((args.panel / "metadata.json").read_text())
        training, test = _supervised(args.data)
        heldout = [Packed.build([record], "cuda") for record in test]
        with gzip.open(args.panel / "pairs.jsonl.gz", "rt") as h:
            pairs = [json.loads(line) for line in h]
        if len(pairs) < 4:
            raise ValueError("the fixed panel needs distinct rollout and tool-boundary pairs")
        boundary = Packed.build([pair[1] for pair in pairs[2:4]], "cuda")
        proof = verified_gate(args.gate, FAMILY)
        for name, strategy in REPLAY.items():
            prepare_output(
                args.out / name,
                {
                    "run_manifest.json": {
                        **git_identity(),
                        "architecture": "class2_dsv41_single_source",
                        "mode": strategy.mode,
                        "radius": strategy.radius,
                        "model_path": args.checkpoint,
                        "steps": args.steps,
                        "frozen_updates": args.frozen_steps,
                        "cp": 8,
                        "ep": 8,
                        "optimizer": "GPU compact BF16 moments",
                        "heldout_tasks": [r["instance_id"] for r in test],
                        "frozen_scope": "same Exact state and frozen original actor/ref logits",
                    },
                    "dataset_stats.json": {"sft": source, "boundary_probe": metadata},
                    "parity_gate.json": proof,
                },
            )
        for name, strategy in REPLAY.items():
            _sft(args.out, cfg, parallel, strategy, name, training, heldout, boundary, args.steps)
            gc.collect()
            torch.cuda.empty_cache()
        if args.frozen_steps:
            _rollout(args.out, cfg, parallel, pairs, args.frozen_steps)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

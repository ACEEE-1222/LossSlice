"""Measure SFT and frozen GRPO updates on sharded checkpoints."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record

from ..config import Experiment
from ..eval.parity_gate import verified_gate
from ..models.loader import load_sharded_checkpoint
from ..trainers.benchmark_data import coordinator_read, distributed_batches, token_advantage
from ..trainers.moe_learner import Strategy, score_frozen, train_step
from ..trainers.optimizer import CompactAdamW
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import append_jsonl, git_identity, prepare_output

ARCHITECTURES = {"hysparse2": "class1_hysparse2", "deepseek_v41": "class2_dsv41_single_source"}
STRATEGIES = {
    "Full": Strategy("full"),
    "Suffix": Strategy("suffix"),
    "Unbalanced": Strategy("exact"),
    "Balanced": Strategy("exact", True),
    "Exact": Strategy("exact", True),
    "B0": Strategy("replay", True, 0),
    "B128": Strategy("replay", True, 128),
    "B256": Strategy("replay", True, 256),
}
ARMS = {
    "hysparse2": ("Full", "Suffix", "Unbalanced", "Balanced"),
    "deepseek_v41": ("Full", "Exact", "B128", "B256"),
}


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("sft", "grpo"), default="sft")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", choices=("qwen3", "qwen3_moe", "glm4_moe"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--data-stats", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--nodes", type=int, nargs="+", required=True)
    parser.add_argument("--cp", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--sft-global-sequences",
        type=int,
        help="Match the number of unique SFT sequences per update across CP/DP layouts.",
    )
    parser.add_argument("--epochs", type=int, choices=(1, 2, 4), nargs="+", default=(1, 2, 4))
    parser.add_argument("--cohort-dirs", action="store_true")
    parser.add_argument("--families", nargs="+", choices=list(ARCHITECTURES), default=ARCHITECTURES)
    parser.add_argument("--arms", nargs="+", choices=list(STRATEGIES))
    parser.add_argument(
        "--optimizer",
        choices=("fused", "compact-cpu", "compact-gpu", "compact-cpu-state"),
        default="fused",
    )
    parser.add_argument("--exact-reference", action="store_true")
    parser.add_argument("--non-expert-world-shard", action="store_true")
    parser.add_argument("--dense-mlp-tile-rows", type=int, default=0)
    parser.add_argument("--decoder-checkpoint-layers", type=int, default=1)
    parser.add_argument("--sft-holdout-length", type=int)
    args = parser.parse_args()
    if args.decoder_checkpoint_layers < 1:
        parser.error("--decoder-checkpoint-layers must be positive")
    if args.dense_mlp_tile_rows < 0 or (
        args.dense_mlp_tile_rows and args.model not in {"qwen3", "glm4_moe"}
    ):
        parser.error("MLP row tiling requires Dense Qwen3 or GLM-4.5-Air")
    if args.non_expert_world_shard and (args.model == "qwen3" or args.cp < 2):
        parser.error("WORLD non-expert sharding requires a MoE with EP=CP>1")
    for value in (args.sft_global_sequences, args.sft_holdout_length):
        if value is not None and (args.task != "sft" or value < 1):
            parser.error("SFT sequence count and holdout length require SFT and a positive value")
    return args


def _model(cfg: Experiment, family: str, parallel: Parallel, args: argparse.Namespace) -> tuple:
    policy, elements = load_sharded_checkpoint(
        cfg,
        family,
        parallel,
        dtype=torch.float32,
        forward_dtype=torch.bfloat16,
        cpu_offload=args.optimizer == "compact-cpu",
        mlp_tile_rows=args.dense_mlp_tile_rows,
        non_expert_world_shard=args.non_expert_world_shard,
        decoder_checkpoint_layers=args.decoder_checkpoint_layers,
    )
    if args.optimizer == "fused":
        optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, fused=True)
    else:
        optimizer = CompactAdamW(
            policy.parameters(),
            lr=cfg.lr,
            moments_on_cpu=args.optimizer == "compact-cpu-state",
        )
    return policy, optimizer, elements


@torch.no_grad()
def _heldout(policy, batch: Packed, parallel: Parallel) -> float:
    policy.eval()
    logits = Strategy("full").evaluate(policy, batch, parallel)
    stats = parallel.mean_metrics(torch.stack((-logits.sum(), logits.new_tensor(logits.numel()))))
    return (stats[0] / stats[1]).item()


def _run_arm(
    args: argparse.Namespace,
    cfg: Experiment,
    family: str,
    arm: str,
    parallel: Parallel,
    batches: dict[int, list[Packed]],
    metadata: dict,
) -> None:
    out = args.out / family / arm
    strategy = STRATEGIES[arm]
    chief = dist.get_rank() == 0
    prepare_output(
        out,
        {
            "run_manifest.json": {
                **git_identity(),
                "kind": "sft" if args.task == "sft" else "frozen_grpo",
                "architecture": ARCHITECTURES[family],
                "model_path": args.checkpoint,
                "arm": arm,
                "optimizer": args.optimizer,
                "dense_mlp_tile_rows": args.dense_mlp_tile_rows,
                "decoder_checkpoint_layers": args.decoder_checkpoint_layers,
                "sft_holdout_length": args.sft_holdout_length,
                "lr": cfg.lr,
                "cp": args.cp,
                "ep": cfg.ep,
                "fsdp_sharding": (
                    "world_non_experts"
                    if args.non_expert_world_shard
                    else "world"
                    if cfg.model == "qwen3"
                    else "dp"
                ),
                "dp": parallel.dp_world,
                "nodes": args.nodes,
                "gpus": dist.get_world_size(),
                "master_dtype": "float32",
                "compute_dtype": "bfloat16",
                "reference": "shared full policy"
                if args.exact_reference
                else "arm-specific scoring",
                "lengths": args.lengths,
                "repeats": args.repeat,
                "reuse_epochs": args.epochs,
                "sft_global_sequences": (
                    (args.sft_global_sequences or parallel.dp_world) if args.task == "sft" else None
                ),
            },
            "dataset_stats.json": metadata,
            "parity_gate.json": coordinator_read(lambda: verified_gate(args.gate, family)),
        },
    )
    score_wall = train_wall = 0.0
    tokens = 0
    for reuse in args.epochs if args.task == "grpo" else (1,):
        policy, optimizer, elements = _model(cfg, family, parallel, args)
        fixed = {}
        if args.task == "grpo":
            policy.eval()
            # Finish all scoring before mutating initial actor/reference weights.
            for length in args.lengths:
                batch = batches[length][0]
                scores = score_frozen(
                    policy,
                    batch,
                    parallel,
                    strategy,
                    token_advantage(batch),
                    exact_reference=args.exact_reference,
                )
                timing = torch.tensor([scores.old_seconds, scores.ref_seconds], device="cuda")
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)
                fixed[length] = scores, timing.tolist()
        policy.train()
        for length in args.lengths:
            for index, batch in enumerate(batches[length]):
                scores, timing = fixed.get(length, (None, (0.0, 0.0)))
                for epoch in range(1, reuse + 1):
                    result = train_step(policy, batch, parallel, optimizer, strategy, frozen=scores)
                    old_s, ref_s = timing if epoch == 1 else (0.0, 0.0)
                    score_wall += old_s + ref_s
                    train_wall += result["t_step_total_s"]
                    tokens += result["global_tokens"]
                    if chief:
                        record = {
                            **result,
                            "target_len": length,
                            "repeat": index,
                            "reuse_epochs": reuse,
                            "learner_pass": epoch,
                            "local_master_elements_rank0": elements,
                            "t_old_logprob_s": old_s,
                            "t_ref_logprob_s": ref_s,
                            "t_update_s": result["t_step_total_s"],
                            "t_learner_with_scoring_s": result["t_step_total_s"] + old_s + ref_s,
                            "cumulative_wall_s": score_wall + train_wall,
                            "cumulative_tokens": tokens,
                        }
                        append_jsonl(out / "step_metrics.jsonl", record)
                        print(json.dumps({"family": family, "arm": arm, **record}), flush=True)
        if args.task == "sft":
            optimizer.zero_grad(set_to_none=True)
            loss = _heldout(policy, batches[0][0], parallel)
            if chief:
                append_jsonl(
                    out / "eval_curve.jsonl", {"eval_nll": loss, "train_wall_s": train_wall}
                )
        del policy, optimizer
        gc.collect()
        torch.cuda.empty_cache()


def experiment(args: argparse.Namespace) -> Experiment:
    return Experiment(
        args.task,
        args.model,
        args.checkpoint,
        str(args.data),
        str(args.out),
        list(args.families),
        ["full"],
        ["exact"],
        args.repeat,
        device="cuda",
        dtype="float32",
        lr=2e-6,
        cp=args.cp,
        ep=1 if args.model == "qwen3" else args.cp,
        fsdp=True,
        activation_checkpointing=True,
        parallel_hook="lossslice.ops.experts:shard_experts",
    )


@record
def main() -> None:
    args = options()
    cfg = experiment(args)
    torch.set_num_threads(4)
    parallel = Parallel.setup(cfg)
    wall = perf_counter()
    batches = distributed_batches(args, parallel)
    metadata = coordinator_read(lambda: json.loads(args.data_stats.read_text()))
    if dist.get_rank() == 0:
        print(json.dumps({"panel_prepare_s": perf_counter() - wall}), flush=True)
    for family in args.families:
        for arm in args.arms or ARMS[family]:
            _run_arm(args, cfg, family, arm, parallel, batches, metadata)
    # A failed rank must report its exception to torchrun before peers
    # leave their collectives. Only coordinate teardown on success.
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

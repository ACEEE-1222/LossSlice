"""Run eight-rank Gemma SFT on a frozen pack plan and retain epoch checkpoints."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)

from ..config import Experiment
from ..models.loader import load_sharded_gemma
from ..trainers.gemma_metrics import step_zero, work_metrics
from ..trainers.moe_learner import Strategy, train_step
from ..trainers.pack_plan import file_sha, read_plan
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import append_jsonl, git_identity, prepare_output, write_json
from .export_gemma import export_weights


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-stats", type=Path)
    for name in ("data", "packs", "eval-panel", "gate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "suffix", "tight_span", "exact"), required=True)
    parser.add_argument("--node", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--check-gradients", action="store_true")
    parser.add_argument("--pilot-steps", type=int, default=0)
    parser.add_argument("--resume-epoch", type=int, default=0)
    parser.add_argument(
        "--final-serving-only",
        action="store_true",
        help="Export the final serving model without writing resumable optimizer checkpoints",
    )
    args = parser.parse_args()
    if args.pilot_steps < 0 or args.resume_epoch < 0 or args.pilot_steps and args.resume_epoch:
        parser.error("start a pilot or resume a completed epoch")
    if args.final_serving_only and (args.pilot_steps or args.resume_epoch):
        parser.error("final-only export requires a complete fresh training run")
    return args


def _parity(path: Path) -> dict:
    data = json.loads(path.read_text())
    for arm in ("suffix", "tight_span", "exact"):
        row = data["gradient_comparisons"][arm]
        if (
            row["missing_gradients"]
            or row["tensors_checked"] != 623
            or not 0 <= row["max_abs_loss_diff"] < 1e-5
            or not 0 <= row["rel_l2_grad_diff"] < 2e-4
        ):
            raise ValueError(f"Gemma real-checkpoint proof did not qualify for {arm}")
    return {"passed": True, "scope": "real checkpoint, native absolute-row reference", **data}


@torch.no_grad()
def _evaluate(policy: torch.nn.Module, samples: list[dict], parallel: Parallel) -> dict:
    policy.eval()
    stats = torch.zeros(2, dtype=torch.float64, device="cuda")
    strategy = Strategy("full")
    for row in samples:
        batch = Packed.build([row], "cuda")
        scores = strategy.evaluate(policy, batch, parallel)
        stats[0] -= scores.sum()
        stats[1] += scores.numel()
    dist.all_reduce(stats)
    return {"eval_nll": (stats[0] / stats[1]).item(), "eval_active_tokens": int(stats[1].item())}


def _checkpoint(
    policy: torch.nn.Module, optimizer: torch.optim.Optimizer, path: Path, *, save: bool
) -> None:
    model, optim = get_state_dict(policy, optimizer)
    if not save:
        if not (path / ".metadata").is_file():
            raise ValueError(f"incomplete training checkpoint: {path}")
        dcp.load({"model": model, "optimizer": optim}, checkpoint_id=path)
        set_state_dict(policy, optimizer, model_state_dict=model, optim_state_dict=optim)
        return
    temp = path.with_suffix(".partial")
    busy = [path.exists() or temp.exists() if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(busy, src=0)
    if busy[0]:
        raise FileExistsError(path)
    dcp.save({"model": model, "optimizer": optim}, checkpoint_id=temp)
    dist.barrier()
    if dist.get_rank() == 0:
        temp.rename(path)
    dist.barrier()


def _export_final(policy: torch.nn.Module, args: argparse.Namespace, epoch: int) -> None:
    state = get_model_state_dict(
        policy, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    if dist.get_rank() == 0:
        export_weights(
            Path(args.checkpoint),
            args.out / "serving",
            state,
            source={
                "source_epoch": epoch,
                "source_run_manifest_sha256": file_sha(args.out / "run_manifest.json"),
            },
        )
    dist.barrier()


def main() -> None:
    started = perf_counter()
    args = options()
    cfg = Experiment(
        "sft",
        "gemma4",
        args.checkpoint,
        str(args.data),
        str(args.out),
        ["hysparse2"],
        ["full"],
        ["exact"],
        1,
        device="cuda",
        dtype="float32",
        lr=args.lr,
        cp=1,
        ep=1,
        fsdp=True,
        activation_checkpointing=True,
    )
    torch.set_num_threads(2)
    parallel = Parallel.setup(cfg)
    rank = dist.get_rank()
    try:
        if parallel.dp_world != 8:
            raise ValueError("this Gemma recipe uses eight data-parallel ranks")
        schedule, packing, table = read_plan(args.data, args.packs, parallel.dp_world, rank)
        if args.resume_epoch >= packing["epochs"]:
            raise ValueError("an existing terminal epoch cannot be resumed")
        proof = _parity(args.gate)
        source = json.loads(args.dataset_stats.read_text()) if args.dataset_stats else packing
        eval_rows = json.loads(args.eval_panel.read_text())
        if not eval_rows or len(eval_rows) % parallel.dp_world:
            raise ValueError("all ranks require an equal number of held-out examples")
        eval_rows = eval_rows[rank :: parallel.dp_world]
        manifest = {
            **git_identity(),
            "kind": "sft",
            "architecture": "class1_native",
            "mode": args.mode,
            "model_path": args.checkpoint,
            "seed": args.seed,
            "lr": args.lr,
            "gpus": parallel.dp_world,
            "nodes": [args.node],
            "fsdp": 2,
            "cp": 1,
            "ep": 1,
            "dtype": "BF16 compute, FP32 master and reduce",
            "packing_plan": packing,
            "packing_sha256": file_sha(args.packs / "steps.jsonl"),
            "parity_sha256": file_sha(args.gate),
            "heldout_sha256": file_sha(args.eval_panel),
            "pilot_steps": args.pilot_steps,
            "check_gradients": args.check_gradients,
        }
        if args.final_serving_only:
            manifest["checkpoint_policy"] = "final_serving_only"
        wall = tokens = 0
        if args.resume_epoch:
            if json.loads((args.out / "run_manifest.json").read_text()) != manifest:
                raise ValueError("cannot resume with changed source, pack plan, or configuration")
            with (args.out / "step_metrics.jsonl").open() as source_stats:
                last = None
                for line in source_stats:
                    last = json.loads(line)
            if last is None or last["epoch"] != args.resume_epoch:
                raise ValueError("step log and checkpoint end at different epochs")
            wall, tokens = last["cumulative_wall_s"], last["cumulative_tokens"]
        else:
            match = [file_sha(args.data) == packing["source_sha256"] if rank == 0 else None]
            dist.broadcast_object_list(match, src=0)
            if not match[0]:
                raise ValueError("tokenized data differs from the packing plan")
            prepare_output(
                args.out,
                {
                    "run_manifest.json": manifest,
                    "dataset_stats.json": source,
                    "parity_gate.json": proof,
                },
            )
        torch.manual_seed(args.seed)
        policy = load_sharded_gemma(cfg, parallel)
        if args.check_gradients:
            if args.resume_epoch or args.seed != 20261205:
                raise ValueError("step zero needs a fresh run and frozen seed")
            step_zero(policy, parallel, schedule[0], table, args.out, args.seed)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, fused=True)
        if args.resume_epoch:
            _checkpoint(policy, optimizer, args.out / f"epoch-{args.resume_epoch}", save=False)
        elif not args.pilot_steps:
            entry = _evaluate(policy, eval_rows, parallel)
            if rank == 0:
                append_jsonl(args.out / "eval_curve.jsonl", {"epoch": 0, **entry})
        policy.train()
        written = 0
        for row in schedule:
            epoch, index = row["epoch"], row["step"]
            if epoch <= args.resume_epoch:
                continue
            selected = [table[i] for i in row["dp_ranks"][rank]["record_indices"]]
            batch = Packed.build(selected, "cuda")
            record = train_step(policy, batch, parallel, optimizer, Strategy(args.mode))
            record.update(work_metrics(record, batch))
            wall += record["t_step_total_s"]
            tokens += record["global_tokens"]
            if rank == 0:
                payload = {
                    **record,
                    "epoch": epoch,
                    "step": index,
                    "cumulative_wall_s": wall,
                    "time_in_updates_s": wall,
                    "process_elapsed_s": perf_counter() - started,
                    "cumulative_tokens": tokens,
                }
                append_jsonl(args.out / "step_metrics.jsonl", payload)
                print(json.dumps(payload), flush=True)
            written += 1
            if args.pilot_steps and written >= args.pilot_steps:
                break
            if not args.pilot_steps and index + 1 == packing["optimizer_steps_per_epoch"]:
                checkpoint_s = 0.0
                if not args.final_serving_only or epoch == packing["epochs"]:
                    begin = perf_counter()
                    if args.final_serving_only:
                        _export_final(policy, args, epoch)
                    else:
                        _checkpoint(policy, optimizer, args.out / f"epoch-{epoch}", save=True)
                    checkpoint_s = perf_counter() - begin
                entry = _evaluate(policy, eval_rows, parallel)
                policy.train()
                if rank == 0:
                    append_jsonl(
                        args.out / "eval_curve.jsonl",
                        {"epoch": epoch, "checkpoint_s": checkpoint_s, **entry},
                    )
        if rank == 0:
            write_json(
                args.out / f"completion-after-epoch{args.resume_epoch}.json",
                {
                    "steps": written,
                    "active_train_s": wall,
                    "time_in_updates_s": wall,
                    "total_wall_s": perf_counter() - started,
                    "input_tokens": tokens,
                    "stopped_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

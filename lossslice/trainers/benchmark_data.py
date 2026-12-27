"""Deterministic panels for the controlled MoE benchmark."""

import argparse
import gzip
import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
import torch.distributed as dist

from .runtime import Packed, Parallel


def read_records(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt") as handle:
        yield from map(json.loads, handle)


def supervised_panel(
    path: Path,
    lengths: list[int],
    replicas: int,
    repeats: int,
    *,
    cohort_dirs: bool,
    holdout_length: int | None = None,
) -> tuple[dict[int, list[dict]], list[dict]]:
    holdout_length = min(lengths) if holdout_length is None else holdout_length
    grouped = {length: [] for length in (*lengths, holdout_length)}
    if not cohort_dirs:
        for row in read_records(path):
            size = len(row["input_ids"])
            for length, selected in grouped.items():
                if abs(size - length) <= length * 0.1:
                    selected.append(row)
    panel = {}
    holdout = []
    for length in grouped:
        if cohort_dirs:
            rows = list(read_records(path / str(length) / "records.jsonl.gz"))
        else:
            rows = grouped[length]
        rows.sort(
            key=lambda row: (
                abs(len(row["input_ids"]) - length),
                str(row.get("trajectory_id", row.get("instance_id"))),
            )
        )
        needed = repeats * replicas
        if len(rows) < needed + (replicas if length == holdout_length else 0):
            raise ValueError(f"insufficient verified {length}-token cohort records")
        if length in lengths:
            panel[length] = rows[:needed]
        if length == holdout_length:
            holdout = rows[needed : needed + replicas]
    return panel, holdout


def frozen_panel(path: Path, length: int, replicas: int) -> list[list[dict]]:
    groups = defaultdict(dict)
    for row in read_records(path / str(length) / "records.jsonl.gz"):
        groups[row["frozen_prompt_id"]][row["environment_reward"]] = row
    complete = [pair for _, pair in sorted(groups.items()) if set(pair) == {0, 1}]
    needed = replicas if replicas % 2 else replicas // 2
    if len(complete) < needed:
        raise ValueError(f"insufficient independently verified {length}-token outcome pairs")
    if replicas % 2:
        return [[pair[0], pair[1]] for pair in complete[:needed]]
    return [[pair[reward]] for pair in complete[: replicas // 2] for reward in (0, 1)]


def token_advantage(batch: Packed) -> torch.Tensor:
    positions = batch.ids.new_tensor(batch.targets)
    ends = batch.ids.new_tensor(batch.offsets[1:])
    advantages = batch.ids.new_tensor(
        [row["group_advantage"] for row in batch.samples], dtype=torch.float32
    )
    return advantages[torch.bucketize(positions, ends, right=True)]


def coordinator_read(read: Callable[[], object]) -> object:
    payload = [None, None]
    if dist.get_rank() == 0:
        try:
            payload[0] = read()
        except (OSError, KeyError, ValueError) as exc:
            payload[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(payload, src=0)
    if payload[1] is not None:
        raise RuntimeError(payload[1])
    return payload[0]


def distributed_batches(args: argparse.Namespace, parallel: Parallel) -> dict[int, list[Packed]]:
    if args.task == "sft":
        width = args.sft_global_sequences or parallel.dp_world
        if width % parallel.dp_world:
            raise ValueError("the global SFT sequence count must divide evenly across DP")
        panels, holdout = coordinator_read(
            lambda: supervised_panel(
                args.data,
                args.lengths,
                width,
                args.repeat,
                cohort_dirs=args.cohort_dirs,
                holdout_length=args.sft_holdout_length,
            )
        )
        batches = {
            length: [
                Packed.build(
                    rows[start + parallel.dp_rank : start + width : parallel.dp_world],
                    "cuda",
                )
                for start in range(0, len(rows), width)
            ]
            for length, rows in panels.items()
        }
        batches[0] = [Packed.build(holdout[parallel.dp_rank :: parallel.dp_world], "cuda")]
        return batches
    panels = coordinator_read(
        lambda: {
            length: frozen_panel(args.data, length, parallel.dp_world) for length in args.lengths
        }
    )
    return {
        length: [Packed.build(rows[parallel.dp_rank], "cuda")] for length, rows in panels.items()
    }

"""Read a frozen packing plan and enforce its token and record accounting."""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


def file_sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def read_plan(data: Path, packs: Path, ranks: int, rank: int) -> tuple:
    stats = json.loads((packs / "packing_stats.json").read_text())
    if stats["data_parallel"] != ranks:
        raise ValueError("packing plan and data-parallel mesh disagree")
    with (packs / "steps.jsonl").open() as source:
        schedule = [json.loads(line) for line in source]
    width = stats["optimizer_steps_per_epoch"]
    actual = [(row["epoch"], row["step"]) for row in schedule]
    expected = [(epoch, i) for epoch in range(1, stats["epochs"] + 1) for i in range(width)]
    if actual != expected:
        raise ValueError("packing plan is missing or reordering declared steps")
    needed = set()
    for epoch in range(stats["epochs"]):
        records = Counter()
        tokens = labels = 0
        for row in schedule[epoch * width : (epoch + 1) * width]:
            if len(row["dp_ranks"]) != ranks:
                raise ValueError("packing group must match the data-parallel rank count")
            for group in row["dp_ranks"]:
                ids = group["record_indices"]
                if not ids or group["tokens"] > stats["sequence_cap"]:
                    raise ValueError("an empty or oversized pack was scheduled")
                records.update(ids)
                tokens += group["tokens"]
                labels += group["targets"]
            needed.update(row["dp_ranks"][rank]["record_indices"])
        if (
            records != Counter(range(stats["source_records"]))
            or tokens != stats["input_tokens_per_epoch"]
            or labels != stats["target_tokens_per_epoch"]
        ):
            raise ValueError("packing altered record or token coverage")
    table = {}
    with gzip.open(data, "rt") as stream:
        for index, line in enumerate(stream):
            if index not in needed:
                continue
            record = json.loads(line)
            ids, targets = record["input_ids"], record["labels"]
            if len(ids) != len(targets) or not targets or targets[0] != -100:
                raise ValueError(f"record {index} has invalid boundaries")
            table[index] = record
    spans = {
        index: (len(row["input_ids"]), sum(label != -100 for label in row["labels"]))
        for index, row in table.items()
    }
    for row in schedule:
        group = row["dp_ranks"][rank]
        size, exposed = zip(*(spans[i] for i in group["record_indices"]), strict=True)
        if sum(size) != group["tokens"] or sum(exposed) != group["targets"]:
            raise ValueError("source tokens or labels do not match frozen pack counts")
    return schedule, stats, table

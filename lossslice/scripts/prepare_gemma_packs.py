"""Build deterministic, sample-preserving packs for Gemma SFT."""

import argparse
import gzip
import json
import random
from bisect import bisect_left, insort
from pathlib import Path

from ..trainers.pack_plan import file_sha


def lengths(data):
    """Count shifted labels without storing the token arrays in the planner."""
    with gzip.open(data, "rt") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            ids, labels = row["input_ids"], row["labels"]
            if not labels or labels[0] != -100 or len(ids) != len(labels):
                raise ValueError(f"expected aligned labels and a masked first token at record {i}")
            n = sum(label != -100 for label in labels)
            if not n:
                raise ValueError(f"record {i} has no supervised positions")
            yield len(ids), n


def pack(sizes, cap, ranks):
    """Best-fit decreasing, splitting whole records back out to fill the last DP step."""
    groups = []
    available = []
    for index in sorted(range(len(sizes)), key=lambda i: -sizes[i][0]):
        length, _ = sizes[index]
        if length > cap:
            raise ValueError(f"record {index} exceeds the sequence cap")
        pos = bisect_left(available, (length,))
        if pos == len(available):
            space, dest = cap, len(groups)
            groups.append([])
        else:
            space, dest = available.pop(pos)
        groups[dest].append(index)
        if space > length:
            insort(available, (space - length, dest))

    while len(groups) % ranks:
        largest = max(groups, key=len)
        if len(largest) == 1:
            raise ValueError("no complete DP step fits this cap without splitting a sample")
        groups.append([largest.pop()])
    return [
        dict(
            record_indices=group,
            tokens=sum(sizes[i][0] for i in group),
            targets=sum(sizes[i][1] for i in group),
        )
        for group in groups
    ]


def build(data, output, *, cap=32768, ranks=8, epochs=3, seed=20261205):
    if min(cap, ranks, epochs) <= 0:
        raise ValueError("cap, ranks and epochs must be positive")
    sizes = list(lengths(data))
    if len(sizes) < ranks:
        raise ValueError("provide at least one training example per rank")
    packs = pack(sizes, cap, ranks)
    stats = dict(
        source_sha256=file_sha(data),
        source_records=len(sizes),
        sequence_cap=cap,
        data_parallel=ranks,
        epochs=epochs,
        seed=seed,
        optimizer_steps_per_epoch=len(packs) // ranks,
        input_tokens_per_epoch=sum(size for size, _ in sizes),
        target_tokens_per_epoch=sum(count for _, count in sizes),
    )
    rng = random.Random(seed)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "steps.jsonl").open("x") as file:
        for epoch in range(1, epochs + 1):
            rng.shuffle(packs)
            # Put full-length packs together for same-shape timing controls.
            packs.sort(key=lambda p: p["tokens"] != cap)
            batches = [packs[i : i + ranks] for i in range(0, len(packs), ranks)]
            rng.shuffle(batches)
            for step, group in enumerate(batches):
                row = dict(epoch=epoch, step=step, dp_ranks=group)
                file.write(json.dumps(row) + "\n")
    (output / "packing_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Tokenized training JSONL.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=32768)
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.data,
                args.out,
                cap=args.cap,
                ranks=args.ranks,
                epochs=args.epochs,
                seed=args.seed,
            )
        )
    )


if __name__ == "__main__":
    main()

"""Deterministic CP minibatches. One long, unpadded OpenResearcher prefix per group."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


@dataclass
class Batch:
    x: torch.Tensor
    pos: torch.Tensor
    keep: torch.Tensor
    labels: torch.Tensor
    targets: list[int]
    count: int
    tokens: torch.Tensor
    key: str


@lru_cache(maxsize=12)
def records(length):
    meta = json.loads(Path("data/manifest.json").read_text())
    return [r for r in meta["records"] if r["n"] > length and r["spans"][0][0] < length]


def validation_offset(length, dp, batches):
    """Locate the last complete held-out batches on the current data layout."""
    start = len(records(length)) // dp - batches
    if batches < 1 or start < 0:
        raise ValueError("insufficient held-out trajectories")
    return start


def batch(length, step, group, pool=None):
    cp = dist.get_world_size(group)
    assert length % (cp * 8) == 0
    dp = dist.get_world_size() // cp
    rank = dist.get_rank()
    eligible = records(length) if pool is None else pool
    assert len(eligible) >= dp, (len(eligible), dp, length)
    rows = [eligible[(dp * step + i) % len(eligible)] for i in range(dp)]
    r = rows[rank // cp]
    start = dist.get_rank(group) * (length // cp)
    stop = start + length // cp
    count = sum(min(b, length) - a for rec in rows for a, b in rec["spans"] if a < length)
    targets = [i for a, b in r["spans"] for i in range(a, min(b, length))]
    indices = [i - start for i in targets if start <= i < stop]
    tokens = np.load(Path("data") / (r["key"] + ".npy"), allow_pickle=False)[: length + 1]
    full = torch.as_tensor(tokens, device="cuda", dtype=torch.long)
    pos = torch.arange(start, stop, device="cuda").view(1, -1)
    keep = torch.tensor(indices, device="cuda", dtype=torch.long)
    return Batch(
        full[start:stop][None],
        pos,
        keep,
        full[start + 1 : stop + 1][keep],
        targets,
        count,
        full,
        r["key"],
    )


def consecutive(step, n):
    """One optimizer batch in data order, independent of the CP microbatch size."""
    if step < 0 or n < 1:
        raise ValueError("invalid step or accumulation count")
    return range(step * n, (step + 1) * n)


def train_batches(length, step, group, n):
    blocks = [batch(length, j, group) for j in consecutive(step, n)]
    # run() returns the local SUM divided by count. This must be the global
    # number of labels over the entire update, even for uneven tool outputs.
    total = sum(b.count for b in blocks)
    if total < 1:
        raise ValueError("empty supervised batch")
    for b in blocks:
        b.count = total
    return blocks

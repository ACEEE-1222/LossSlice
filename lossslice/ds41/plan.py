"""Token-space replay and exact dependence cones for DeepSeek-V4.1-Flash's homogeneous SWA."""

from dataclasses import dataclass

import numpy as np


def segments(targets, length, mode, depth=20, radius=127):
    """Return sets of physical input rows (plus final outputs) at each depth."""
    t = np.asarray(targets, dtype=np.int64)
    if t.ndim != 1 or not len(t) or np.any(np.diff(t) < 1) or t[0] < 0 or t[-1] >= length:
        raise ValueError("expected sorted, unique in-bounds target rows")
    if mode.startswith("pad") and mode[3:].isdigit():
        # Numerical control. Duplicate only the last physical position. No loss
        # term or earlier key may refer to an added position.
        a = np.pad(np.arange(length), (0, int(mode[3:])), mode="edge")
        return (a,) * (depth + 1)
    if mode in ("dense", "full"):
        return (np.arange(length),) * (depth + 1)
    if mode == "tight":
        t = np.arange(t[0], t[-1] + 1)
    elif mode != "exact" and not (mode.startswith("b") and mode[1:].isdigit()):
        raise ValueError(mode)
    cap = int(mode[1:]) if mode.startswith("b") else length
    starts = t[np.r_[True, np.diff(t) > 1]]
    stops = t[np.r_[np.diff(t) > 1, True]] + 1
    rows = {}
    result = []
    for layer in range(depth + 1):
        reach = min((depth - layer) * radius, cap)
        if reach not in rows:
            delta = np.zeros(length + 1, dtype=np.int32)
            np.add.at(delta, np.maximum(starts - reach, 0), 1)
            delta[stops] -= 1
            rows[reach] = np.flatnonzero(np.cumsum(delta[:-1]))
        result.append(rows[reach])
    return tuple(result)


@dataclass
class Move:
    take: np.ndarray
    send: list[int]
    recv: list[int]


def shard(rows, cp, rank):
    """Pad only for equal size CP. Duplicates cannot own keys or loss terms."""
    n = (len(rows) + cp - 1) // cp
    ids = rank * n + np.arange(n)
    return rows[np.minimum(ids, len(rows) - 1)], ids < len(rows)


def transition(src, dst, cp, rank):
    """Compute local send indices in destination order, including padding copies."""
    if np.array_equal(src, dst):
        return None
    sw = (len(src) + cp - 1) // cp
    dw = (len(dst) + cp - 1) // cp
    ids = np.searchsorted(src, dst)
    assert np.array_equal(src[ids], dst)
    ids = np.pad(ids, (0, dw * cp - len(dst)), mode="edge")
    owner = ids // sw
    select = np.flatnonzero(owner == rank)
    take = ids[select] - sw * rank
    send = np.bincount(select // dw, minlength=cp)
    recv = np.bincount(owner[rank * dw : (rank + 1) * dw], minlength=cp)
    return Move(take, send.tolist(), recv.tolist())


def slots(src, queries, length, width=128):
    """Use original positions so a gap cannot become a new local edge."""
    inv = np.full(length + width, -1, dtype=np.int32)
    # Distinct identifiers always point to the first (nonpadding) copy.
    row = np.flatnonzero(np.r_[True, np.diff(src) > 0])
    inv[src[row]] = row
    physical = np.maximum(queries[:, None] + 1 - width, 0) + np.arange(width)
    return np.where(physical <= queries[:, None], inv[physical], -1)


def overlapping_ranges(src, dst, cp, rank, width=128):
    """Send only the input intervals needed by each output rank after rows shrink.

    Each destination gets one contiguous slice of the old key array. Attention
    retains exact physical IDs within that slice, including gaps and causality.
    Overlaps are intentional. The reverse exchange sums gradients at the source.
    """
    sw = (len(src) + cp - 1) // cp
    dw = (len(dst) + cp - 1) // cp
    idx = np.arange(cp) * dw
    first = dst[np.minimum(idx, len(dst) - 1)]
    last = dst[np.minimum(idx + dw - 1, len(dst) - 1)]
    left = np.searchsorted(src, first - width + 1)
    right = np.searchsorted(src, last, side="right")
    base = np.arange(cp) * sw
    lo = np.maximum(base[:, None], left)
    hi = np.minimum(base[:, None] + sw, right)
    counts = (hi - lo).clip(min=0)
    starts = lo[rank] - base[rank]
    take = np.concatenate([np.arange(i, i + c) for i, c in zip(starts, counts[rank], strict=True)])
    return int(left[rank]), Move(take, counts[rank].tolist(), counts[:, rank].tolist())

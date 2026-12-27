"""Distribution drift indexed by the distance after a tool return."""

from math import log

import torch
from torch import Tensor

TOOL_BUCKETS = (("1-8", 1, 8), ("9-32", 9, 32), ("33-128", 33, 128), ("129+", 129, None))


def boundary_sums(reference: Tensor, replay: Tensor, selected: Tensor, offsets: Tensor) -> Tensor:
    if (
        reference.shape != replay.shape
        or reference.shape[:-1] != offsets.shape
        or selected.shape != offsets.shape
    ):
        raise ValueError("expected aligned distributions, chosen tokens and tool-relative offsets")
    a, b = reference.float().log_softmax(-1), replay.float().log_softmax(-1)
    kl = (a.exp() * (a - b)).sum(-1)
    log_ratio = (b - a).gather(-1, selected[..., None]).squeeze(-1)
    flip = a.argmax(-1) != b.argmax(-1)
    totals = []
    for _, lo, hi in TOOL_BUCKETS:
        mask = offsets >= lo
        if hi is not None:
            mask &= offsets <= hi
        ratio = log_ratio[mask]
        totals.append(
            torch.stack(
                (
                    mask.sum(),
                    kl[mask].sum(),
                    -ratio.sum(),
                    (ratio > log(2)).sum(),
                    (ratio.abs() > log(2)).sum(),
                    flip[mask].sum(),
                )
            )
        )
    return torch.stack(totals).double()


def boundary_probe(reference: Tensor, replay: Tensor, selected: Tensor, offsets: Tensor) -> dict:
    sums = boundary_sums(reference, replay, selected, offsets)
    return {
        bucket: {
            "count": int(n),
            "mean_kl": kl / n if n else None,
            "spikes": int(up),
            "flips": int(flips),
        }
        for (bucket, _, _), (n, kl, _, up, _, flips) in zip(
            TOOL_BUCKETS, sums.tolist(), strict=True
        )
    }

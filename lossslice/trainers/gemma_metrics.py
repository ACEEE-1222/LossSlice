"""Gather rank-local work and CUDA phases outside the optimizer-step timer."""

from bisect import bisect_left
from itertools import pairwise

import torch
import torch.distributed as dist

PHASES = (
    "producer_fwd",
    "consumer_fwd",
    "consumer_bwd",
    "producer_bwd",
    "loss",
    "relocate_fwd",
    "relocate_bwd",
    "shared_kv_grad_bwd",
)


def span_sizes(batch):
    span = suffix = 0
    for lo, hi in pairwise(batch.offsets):
        a, b = bisect_left(batch.targets, lo), bisect_left(batch.targets, hi)
        if b > a:
            suffix += hi - batch.targets[a]
            span += batch.targets[b - 1] - batch.targets[a] + 1
    return (len(batch.ids), suffix, span, len(batch.targets))


def work_metrics(record, batch):
    packed = torch.tensor(
        [[*span_sizes(batch), record["active_rows"], *(record["t_" + k + "_s"] for k in PHASES)]],
        device=batch.ids.device,
        dtype=torch.float64,
    )
    if dist.is_initialized():
        ranks = torch.empty(
            (dist.get_world_size(), packed.size(1)), dtype=packed.dtype, device=packed.device
        )
        dist.all_gather_into_tensor(ranks, packed)
    else:
        ranks = packed
    raw = ranks.cpu().tolist()
    totals = [sum(r[j] for r in raw) for j in range(5)]
    tokens, suffix, tight, exact, active = totals
    if tokens != record["global_tokens"] or exact != record["global_target_tokens"]:
        raise ValueError("packed DP count mismatch")
    return {
        "global_active_rows": active,
        "global_active_fraction": active / tokens,
        "slowest_rank_active_rows": max(r[4] for r in raw),
        "max_rank_active_fraction": max(r[4] / r[0] for r in raw),
        "internal_gap_rows": int(tight - exact),
        "tight_span_rows": int(tight),
        "exact_rows": int(exact),
        "suffix_rows": int(suffix),
        "dp_columns": ["tokens", "suffix", "tight_span", "exact", "active", *PHASES],
        "dp_by_rank": raw,
        **{f"max_dp_{k}_s": max(r[5 + j] for r in raw) for j, k in enumerate(PHASES)},
    }


def step_zero(policy, mesh, row, table, out, seed):
    from ..scripts.gemma_strong_baseline import parity
    from .runtime import Packed

    ids = row["dp_ranks"][dist.get_rank()]["record_indices"]
    batch = Packed.build([table[i] for i in ids], "cuda")
    sizes = [None] * mesh.dp_world
    dist.all_gather_object(sizes, span_sizes(batch))
    policy.train()
    parity(policy, mesh, (row["step"], batch, sizes), out)
    torch.cuda.empty_cache()
    torch.manual_seed(seed)

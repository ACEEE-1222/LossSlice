"""Absolute-row masks and run-based attention for packed Shared-KV readers."""

from dataclasses import dataclass
from functools import lru_cache
from inspect import signature
from itertools import pairwise

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask

from ..planner.dependency import RowIds
from ..planner.layout import Layout


def layout_positions(
    layout: Layout, device: str | torch.device, capacity: int | None = None
) -> Tensor:
    """Pad to a fixed bucket before a compiled call. -1 denotes a discarded row."""
    rows = layout.padded_positions()
    if capacity is not None:
        if len(rows) > capacity:
            raise ValueError("layout exceeds the selected bucket")
        rows += (-1,) * (capacity - len(rows))
    return torch.tensor(rows, device=device, dtype=torch.long)


def visible(q: Tensor, k: Tensor, segments: Tensor, radius: Tensor) -> Tensor:
    """Broadcast absolute rows. A negative scalar radius means global causal."""
    distance = q - k
    same = segments[q.clamp_min(0)] == segments[k.clamp_min(0)]
    return (q >= 0) & (k >= 0) & same & (distance >= 0) & ((radius < 0) | (distance <= radius))


def block_table(
    qrows: Tensor, krows: Tensor, segments: Tensor, radius: Tensor, block: int = 128
) -> tuple[Tensor, Tensor]:
    """Find exact column-block intervals for packed ordered layouts with -1 holes.

    Valid keys and segment IDs are ordered. Each query has one eligible key
    interval. Difference counts union those intervals per query block without
    constructing token pairs. Peak storage is O(Q + K + ceil(Q/B)*ceil(K/B)).
    """
    nq, nk = (len(qrows) + block - 1) // block, (len(krows) + block - 1) // block
    table = qrows.new_zeros(nq * (nk + 1), dtype=torch.int32)
    if len(krows) and len(qrows):
        ordered, physical = krows.masked_fill(krows < 0, len(segments)).sort(stable=True)
        q = qrows.clamp_min(0)
        start = torch.searchsorted(segments, segments[q])
        lo = torch.where(radius < 0, start, torch.maximum(start, q - radius))
        # Map each causal interval back to physical tiles in the padded key buffer.
        first = torch.searchsorted(ordered, lo)
        stop = torch.searchsorted(ordered, q, right=True)
        real = (qrows >= 0) & (first < stop)
        left = physical[first.clamp_max(len(krows) - 1)] // block
        right = physical[(stop - 1).clamp_min(0)] // block
        # Padding may read column zero; its eventual output and gradients are zero.
        offset = (torch.arange(len(q), device=q.device) // block) * (nk + 1)
        weight = (real | (qrows < 0)).int()
        table.scatter_add_(0, offset + torch.where(qrows < 0, 0, left), weight)
        table.scatter_add_(0, offset + torch.where(qrows < 0, 0, right) + 1, -weight)
    hits = table.view(nq, nk + 1)[:, :nk].cumsum(-1) > 0
    valid_blocks = F.pad(krows >= 0, (0, nk * block - len(krows))).view(nk, block).any(1)
    hits = hits & valid_blocks
    if nk:
        dummy = F.pad(qrows < 0, (0, nq * block - len(qrows))).view(nq, block).any(1)
        hits = hits | (dummy[:, None] & (torch.arange(nk, device=qrows.device) == 0))
    counts = hits.sum(-1, dtype=torch.int32)
    indices = hits.int().argsort(dim=-1, descending=True, stable=True)
    return counts[None, None], indices.int()[None, None]


def flex_mask(
    qrows: Tensor, krows: Tensor, segments: Tensor, radius: Tensor, block: int = 128
) -> BlockMask:

    counts, indices = block_table(qrows, krows, segments, radius, block)

    def predicate(b, h, qi, ki):
        q = qrows[qi.clamp(max=len(qrows) - 1)]
        k = krows[ki.clamp(max=len(krows) - 1)]
        return (
            (qi < len(qrows))
            & (ki < len(krows))
            & (visible(q, k, segments, radius) | ((q < 0) & (ki == 0)))
        )

    return BlockMask.from_kv_blocks(
        counts,
        indices,
        BLOCK_SIZE=block,
        mask_mod=predicate,
        seq_lengths=(len(qrows), len(krows)),
    )


@dataclass(frozen=True)
class Runs:
    queries: tuple[int, ...]
    keys: tuple[int, ...]
    cu_q: tuple[int, ...]
    cu_k: tuple[int, ...]

    @classmethod
    def build(
        cls, rows: RowIds, offsets: RowIds, radius: int | None = None, *, key_alignment: int = 1
    ) -> "Runs":
        """Split queries at gaps and sample boundaries; keys are packed dense.

        A run's keys end at its last query, so bottom-right causal alignment
        exactly reconstructs the original positions even after a query gap.
        For local attention the first query bounds the earliest needed key.
        """
        from bisect import bisect_right

        if radius is not None and radius < 0:
            raise ValueError("a packed local window requires a nonnegative radius")
        if key_alignment <= 0:
            raise ValueError("key alignment must be positive")
        queries = []
        keys = []
        cu_q = [0]
        cu_k = [0]
        i = 0
        while i < len(rows):
            if rows[i] == -1:
                i += 1
                continue
            start = rows[i]
            sample = bisect_right(offsets, start) - 1
            if sample < 0 or sample + 1 >= len(offsets):
                raise ValueError("query row outside packed offsets")
            j = i + 1
            while j < len(rows) and rows[j] == rows[j - 1] + 1 and rows[j] < offsets[sample + 1]:
                j += 1
            queries.extend(range(i, j))
            origin = offsets[sample]
            first = origin if radius is None else max(origin, start - radius)
            first = origin + (first - origin) // key_alignment * key_alignment
            keys.extend(range(first, rows[j - 1] + 1))
            cu_q.append(len(queries))
            cu_k.append(len(keys))
            i = j
        return cls(tuple(queries), tuple(keys), tuple(cu_q), tuple(cu_k))


def _sdpa(q, k, v, mask, scale):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale, enable_gqa=q.size(1) != k.size(1)
    )


@lru_cache(maxsize=1)
def _varlen_kernel():
    from torch.nn.attention.varlen import varlen_attn

    return varlen_attn, "enable_gqa" in signature(varlen_attn).parameters


def packed_varlen_attention(q, k, v, cu_q, cu_k, max_q, max_k, *, scale, window_size):
    """Dispatch packed attention across PyTorch's implicit and explicit GQA APIs."""
    kernel, explicit_gqa = _varlen_kernel()
    kwargs = {"enable_gqa": q.size(1) != k.size(1)} if explicit_gqa else {}
    return kernel(q, k, v, cu_q, cu_k, max_q, max_k, scale=scale, window_size=window_size, **kwargs)


def _run_attention(q, k, v, plan, radius, scale):
    qi = torch.tensor(plan.queries, device=q.device, dtype=torch.long)
    ki = torch.tensor(plan.keys, device=q.device, dtype=torch.long)
    qs, ks, vs = q.index_select(2, qi), k.index_select(2, ki), v.index_select(2, ki)
    if not plan.queries:
        return q * 0 + (k.sum() + v.sum()) * 0
    if q.is_cuda:
        if q.size(0) != 1:
            raise ValueError("varlen expects one packed batch")

        def pointers(values):
            return torch.tensor(values, dtype=torch.int32, device=q.device)

        def longest(values):
            return max(b - a for a, b in pairwise(values))

        out = (
            packed_varlen_attention(
                *(x[0].transpose(0, 1).contiguous() for x in (qs, ks, vs)),
                pointers(plan.cu_q),
                pointers(plan.cu_k),
                longest(plan.cu_q),
                longest(plan.cu_k),
                scale=scale,
                window_size=(radius, 0),
            )
            .transpose(0, 1)
            .unsqueeze(0)
        )
    else:
        chunks = []
        for i in range(len(plan.cu_q) - 1):
            a, b = plan.cu_q[i : i + 2]
            c, d = plan.cu_k[i : i + 2]
            gap = torch.arange(d - c - (b - a), d - c)[:, None] - torch.arange(d - c)
            mask = gap >= 0 if radius < 0 else (gap >= 0) & (gap <= radius)
            chunks.append(_sdpa(qs[:, :, a:b], ks[:, :, c:d], vs[:, :, c:d], mask, scale))
        out = torch.cat(chunks, dim=2)
    return torch.zeros_like(q).index_copy(2, qi, out)


def cpu_block_attention(
    q: Tensor, k: Tensor, v: Tensor, block_mask: BlockMask, scale: float | None = None
) -> Tensor:
    """Evaluate the Flex token predicate on CPU; recompute one query tile in backward."""
    from torch.utils.checkpoint import checkpoint

    keys = torch.arange(k.size(2), device=q.device)[None]

    def tile(x: Tensor, key: Tensor, val: Tensor, rows: Tensor) -> Tensor:
        allowed = block_mask.mask_mod(0, 0, rows[:, None], keys)
        return _sdpa(x, key, val, allowed, scale)

    rows = torch.arange(q.size(2), device=q.device)
    return torch.cat(
        [
            checkpoint(tile, x, k, v, r, use_reentrant=False)
            for x, r in zip(q.split(128, dim=2), rows.split(128), strict=True)
        ],
        dim=2,
    )


@lru_cache(maxsize=1)
def _compiled_attention():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=True, fullgraph=True)


def sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    qrows: Tensor,
    krows: Tensor,
    segments: Tensor,
    radius: int | Tensor | None = None,
    *,
    runs: Runs | None = None,
    scale: float | None = None,
    block_mask: BlockMask | None = None,
) -> Tensor:
    """Inputs [batch, heads, rows, dim]. Supply Runs only for dense packed keys."""
    if runs is not None:
        return _run_attention(q, k, v, runs, -1 if radius is None else radius, scale)
    radius = torch.as_tensor(-1 if radius is None else radius, device=q.device)
    if not len(qrows) or not len(krows):
        return q * 0 + (k.sum() + v.sum()) * 0
    if q.is_cuda or block_mask is not None or max(len(qrows), len(krows)) > 2048:
        from torch.nn.attention.flex_attention import flex_attention

        if block_mask is None:
            block_mask = flex_mask(qrows, krows, segments, radius)
        if q.is_cuda:
            runner = _compiled_attention() if max(len(qrows), len(krows)) > 4096 else flex_attention
            out = runner(
                q, k, v, block_mask=block_mask, scale=scale, enable_gqa=q.size(1) != k.size(1)
            )
        else:
            out = cpu_block_attention(q, k, v, block_mask, scale)
    else:
        mask = visible(qrows[:, None], krows[None], segments, radius)
        mask = mask | ((qrows < 0)[:, None] & (torch.arange(len(krows), device=q.device) == 0))
        out = _sdpa(q, k, v, mask, scale)
    return out.masked_fill((qrows < 0)[None, None, :, None], 0)

"""Bound Gemma's native packed attention masks without changing their causal support."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..ops.masks import Runs, _run_attention
from ..planner.dependency import RowIds


@dataclass(frozen=True)
class GlobalChunks:
    rows: RowIds
    offsets: RowIds
    mask_budget: int = 16 << 20


def _global(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    plan: GlobalChunks,
    **kwargs,
) -> Tensor:
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if len(plan.rows) != query.size(2) or plan.offsets[-1] != key.size(2):
        raise ValueError("absolute-row plan does not match native attention inputs")
    rows = torch.tensor(plan.rows, dtype=torch.long, device=query.device)
    columns = torch.arange(key.size(2), device=key.device)

    def masked(q: Tensor, k: Tensor, v: Tensor, qr: Tensor, kr: Tensor) -> Tensor:
        allowed = (qr[:, None] >= kr[None, :])[None, None]
        output, _ = sdpa_attention_forward(module, q, k, v, allowed, **kwargs)
        return output

    outputs = []
    for start, end in pairwise(plan.offsets):
        length = end - start
        lo = bisect_left(plan.rows, start)
        hi = bisect_left(plan.rows, end, lo=lo)
        # A mask-free SDPA call can still materialize the full score matrix
        # when the device lacks a fused kernel for Gemma's global head size.
        if hi - lo == length and length * length <= plan.mask_budget:
            result, _ = sdpa_attention_forward(
                module,
                query[:, :, lo:hi],
                key[:, :, start:end],
                value[:, :, start:end],
                None,
                **kwargs,
            )
            outputs.append(result)
            continue
        width = max(1, plan.mask_budget // length)
        for a in range(lo, hi, width):
            b = min(a + width, hi)
            end_k = plan.rows[b - 1] + 1
            inputs = (
                query[:, :, a:b],
                key[:, :, start:end_k],
                value[:, :, start:end_k],
                rows[a:b],
                columns[start:end_k],
            )
            result = (
                checkpoint(masked, *inputs, use_reentrant=False)
                if torch.is_grad_enabled()
                else masked(*inputs)
            )
            outputs.append(result)
    if not outputs:
        return query.transpose(1, 2) * 0 + (key.sum() + value.sum()) * 0
    return torch.cat(outputs, dim=1)


def packed_attention(
    module: nn.Module,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Runs | GlobalChunks,
    **kwargs,
) -> tuple[Tensor, None]:
    if kwargs.get("dropout", 0.0) or kwargs.get("softcap"):
        raise ValueError("native Gemma attention requires default score modifiers")
    if isinstance(mask, GlobalChunks):
        return _global(module, q, k, v, mask, **kwargs), None
    if isinstance(mask, Runs):
        result = _run_attention(q, k, v, mask, module.sliding_window - 1, kwargs.get("scaling"))
        return result.transpose(1, 2).contiguous(), None
    raise TypeError("expected an absolute Gemma attention plan")

"""Ulysses sequence/head transposes and per-forward packed attention geometry."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn.functional import pad, scaled_dot_product_attention

from ..planner.dependency import RowIds
from ..planner.layout import Layout, balanced, by_owner
from .masks import flex_mask, layout_positions, packed_varlen_attention, sparse_attention
from .relocate import _Exchange, relocate


def _exchange(x: Tensor, group: dist.ProcessGroup) -> Tensor:
    splits = [1] * x.size(0)
    return _Exchange.apply(x.contiguous(), splits, splits, group)


def _to_heads(x: Tensor, world: int, width: int, group: dist.ProcessGroup) -> Tensor:
    # One destination per head shard. Receive global tokens in source-rank order.
    x = pad(x[0], (0, 0, 0, width - x.size(2))).unflatten(0, (world, -1))
    return _exchange(x, group).transpose(0, 1).flatten(1, 2)[None]


def _to_rows(x: Tensor, world: int, count: int, group: dist.ProcessGroup) -> Tensor:
    by_rank = x[0].unflatten(1, (world, -1)).transpose(0, 1).contiguous()
    return _exchange(by_rank, group).flatten(0, 1)[None, :, :count]


@dataclass
class Context:
    offsets: RowIds
    segments: Tensor
    rank: int = 0
    world: int = 1
    group: dist.ProcessGroup | None = None
    balance: bool = True
    masks: dict = field(default_factory=dict)

    def layout(self, rows: RowIds, owner: bool = False) -> Layout:
        if self.balance and not owner:
            return balanced(rows, self.world)
        width = (self.offsets[-1] + self.world - 1) // self.world
        return by_owner(rows, width, self.world)

    def ids(self, layout: Layout) -> Tensor:
        return self.segments.new_tensor(layout.parts[self.rank])

    def move(self, x: Tensor, source: Layout, dest: Layout) -> Tensor:
        return relocate(x[0], source, dest, self.rank, self.group)[None]

    def attend(
        self,
        q: Tensor,
        kv: tuple[Tensor, Tensor],
        queries: Layout,
        keys: Layout,
        radius: int | None,
        scale: float,
        fn: Callable = sparse_attention,
    ) -> Tensor:
        k, v = kv
        if self.world > 1:
            if q.size(1) % self.world:
                raise ValueError("query heads must divide evenly across the CP group")
            if k.size(1) % self.world:
                replicas = q.size(1) // k.size(1)
                k, v = (t.repeat_interleave(replicas, dim=1) for t in kv)
            q = _to_heads(q, self.world, max(queries.counts), self.group)
            k, v = (_to_heads(t, self.world, max(keys.counts), self.group) for t in (k, v))
        # Use the native causal kernel when rows are the original ordered
        # sequence. CP padding is at the end and never participates in attention.
        length = self.offsets[-1]
        ordered_origins = queries == keys and tuple(
            row for part in queries.parts for row in part
        ) == tuple(range(length))
        if (
            radius is None
            and len(self.offsets) > 2
            and ordered_origins
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.size(2) >= length
        ):
            cuts = torch.tensor(self.offsets, dtype=torch.int32, device=q.device)
            longest = max(b - a for a, b in zip(self.offsets[:-1], self.offsets[1:], strict=True))
            qkv = [value[0, :, :length].transpose(0, 1).contiguous() for value in (q, k, v)]
            packed = packed_varlen_attention(
                *qkv,
                cuts,
                cuts,
                longest,
                longest,
                scale=scale,
                window_size=(-1, 0),
            )
            out = packed.transpose(0, 1)[None]
            if self.world == 1:
                return out
            return _to_rows(
                pad(out, (0, 0, 0, q.size(2) - length)),
                self.world,
                queries.counts[self.rank],
                self.group,
            )
        if (
            radius is None
            and len(self.offsets) == 2
            and ordered_origins
            and q.is_cuda
            and q.size(2) >= length
        ):
            attended = scaled_dot_product_attention(
                q[:, :, :length],
                k[:, :, :length],
                v[:, :, :length],
                is_causal=True,
                scale=scale,
                enable_gqa=q.size(1) != k.size(1),
            )
            if self.world == 1:
                return attended
            tail = q.size(2) - length
            return _to_rows(
                pad(attended, (0, 0, 0, tail)), self.world, queries.counts[self.rank], self.group
            )

        # Padded physical rows carry their original positions across the head exchange.
        qr = layout_positions(queries, q.device)
        kr = layout_positions(keys, q.device)
        mask = None
        if q.is_cuda or max(len(qr), len(kr)) > 2048:
            key = (queries, keys, radius)
            if key not in self.masks:
                self.masks[key] = flex_mask(
                    qr, kr, self.segments, qr.new_tensor(-1 if radius is None else radius)
                )
            mask = self.masks[key]
        out = fn(q, k, v, qr, kr, self.segments, radius, scale=scale, block_mask=mask)
        if self.world == 1:
            return out
        return _to_rows(out, self.world, queries.counts[self.rank], self.group)

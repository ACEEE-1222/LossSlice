"""Producer/reader boundary and small CPU reference components."""

from dataclasses import dataclass
from itertools import pairwise
from math import sqrt
from typing import Protocol

import torch
from torch import Tensor, nn

from ..planner.dependency import Mode, RowIds, reader_plan


@dataclass(frozen=True)
class KeyValue:
    key: Tensor
    value: Tensor


@dataclass(frozen=True)
class BoundaryState:
    """Packed activations and shared K/V that readers consume without edits."""

    hidden: Tensor
    segment_ids: Tensor
    shared_kv: tuple[KeyValue, ...]


class SharedKVAdapter(Protocol):
    radii: RowIds

    def produce(self, tokens: Tensor, offsets: RowIds) -> BoundaryState: ...

    def read(
        self,
        layer: int,
        hidden: Tensor,
        inputs: Tensor,
        outputs: Tensor,
        state: BoundaryState,
    ) -> Tensor: ...


def attend(query: Tensor, kv: KeyValue, mask: Tensor) -> Tensor:
    score = query @ kv.key.transpose(0, 1) / sqrt(query.size(-1))
    return score.masked_fill(~mask, -torch.inf).softmax(dim=-1) @ kv.value


def causal_mask(query: Tensor, keys: Tensor, segments: Tensor, radius: int | None = None) -> Tensor:
    distance = query[:, None] - keys[None, :]
    same = segments[query, None] == segments[keys][None, :]
    visible = same & (distance >= 0)
    return visible if radius is None else visible & (distance <= radius)


def positions(rows: RowIds, reference: Tensor) -> Tensor:
    return torch.tensor(rows, dtype=torch.long, device=reference.device)


class SharedProjection(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, hidden: Tensor) -> KeyValue:
        return KeyValue(self.key(hidden), self.value(hidden))


class ReferenceProducer(nn.Module):
    """A causal encoder used to test dependencies and gradients."""

    def __init__(self, width: int, sources: int) -> None:
        super().__init__()
        self.stem = nn.Linear(width, width)
        self.q = nn.Linear(width, width, bias=False)
        self.encoder_kv = SharedProjection(width)
        self.sources = nn.ModuleList(SharedProjection(width) for _ in range(sources))

    def forward(self, tokens: Tensor, offsets: RowIds) -> BoundaryState:
        hidden = self.stem(tokens)
        lengths = positions(
            tuple(stop - start for start, stop in pairwise(offsets)),
            hidden,
        )
        samples = torch.arange(len(lengths), device=hidden.device)
        segment_ids = samples.repeat_interleave(lengths, output_size=len(hidden))
        rows = torch.arange(len(hidden), device=hidden.device)
        propagated = attend(
            self.q(hidden),
            self.encoder_kv(hidden),
            causal_mask(rows, rows, segment_ids),
        )
        hidden = hidden + propagated
        return BoundaryState(
            hidden,
            segment_ids,
            tuple(projection(hidden) for projection in self.sources),
        )


def execute(
    adapter: SharedKVAdapter,
    tokens: Tensor,
    offsets: RowIds,
    targets: RowIds,
    *,
    mode: Mode = "exact",
    replay_radius: int | None = None,
) -> Tensor:
    """Return prediction-row decoder states, preserving encoder gradients."""
    plan = reader_plan(
        targets,
        offsets,
        adapter.radii,
        mode=mode,
        replay_radius=replay_radius,
    )
    if tokens.size(0) != offsets[-1]:
        raise ValueError("token count must match packed offsets")
    state = adapter.produce(tokens, offsets)
    rows = positions(plan.rows[0], tokens)
    hidden = state.hidden.index_select(0, rows)
    for layer, next_rows in enumerate(plan.rows[1:]):
        outputs = positions(next_rows, tokens)
        hidden = adapter.read(layer, hidden, rows, outputs, state)
        rows = outputs
    if plan.rows[-1] != targets:
        indices = torch.searchsorted(rows, positions(targets, tokens))
        return hidden.index_select(0, indices)
    return hidden

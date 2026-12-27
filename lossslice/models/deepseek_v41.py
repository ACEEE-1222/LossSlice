"""Shared-KV reference decoder with one global K/V source and per-layer local writeback."""

import torch
from torch import Tensor, nn

from ..planner.dependency import RowIds
from .adapter import (
    BoundaryState,
    ReferenceProducer,
    SharedProjection,
    attend,
    causal_mask,
)


class DeepSeekV41Reference(nn.Module):
    """A 128-token window covers the current row and 127 predecessors."""

    def __init__(self, width: int, depth: int, window: int = 128) -> None:
        super().__init__()
        if depth < 1 or window < 1:
            raise ValueError("reader depth and window must be positive")
        self.radii = (window - 1,) * depth
        self.producer = ReferenceProducer(width, sources=1)
        self.queries = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(depth))
        self.local_kv = nn.ModuleList(SharedProjection(width) for _ in range(depth))
        self.outputs = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))

    def produce(self, tokens: Tensor, offsets: RowIds) -> BoundaryState:
        return self.producer(tokens, offsets)

    def read(
        self,
        layer: int,
        hidden: Tensor,
        inputs: Tensor,
        outputs: Tensor,
        state: BoundaryState,
    ) -> Tensor:
        residual = hidden.index_select(0, torch.searchsorted(inputs, outputs))
        query = self.queries[layer](residual)
        keys = torch.arange(len(state.hidden), device=outputs.device)
        global_read = attend(
            query,
            state.shared_kv[0],
            causal_mask(outputs, keys, state.segment_ids),
        )
        local_read = attend(
            query,
            self.local_kv[layer](hidden),
            causal_mask(outputs, inputs, state.segment_ids, self.radii[layer]),
        )
        return residual + self.outputs[layer](global_read + local_read).tanh()

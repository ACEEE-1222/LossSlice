"""Reference reader for the zero-writeback shared-KV family."""

import torch
from torch import Tensor, nn

from ..planner.dependency import RowIds
from .adapter import BoundaryState, ReferenceProducer, attend, causal_mask


class HySparse2Reference(nn.Module):
    """One or more read-only K/V projections of the same encoder output."""

    def __init__(self, width: int, source_by_layer: RowIds) -> None:
        super().__init__()
        if not source_by_layer or set(source_by_layer) != set(range(max(source_by_layer) + 1)):
            raise ValueError("source IDs must be consecutive from zero")
        self.source_by_layer = source_by_layer
        self.radii = (0,) * len(source_by_layer)
        self.producer = ReferenceProducer(width, max(source_by_layer) + 1)
        self.queries = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in source_by_layer)
        self.outputs = nn.ModuleList(nn.Linear(width, width) for _ in source_by_layer)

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
        keys = torch.arange(len(state.hidden), device=outputs.device)
        readout = attend(
            self.queries[layer](residual),
            state.shared_kv[self.source_by_layer[layer]],
            causal_mask(outputs, keys, state.segment_ids),
        )
        return residual + self.outputs[layer](readout).tanh()

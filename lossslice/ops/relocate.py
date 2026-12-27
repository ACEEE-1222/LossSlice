"""Exchange active token rows between their original and requested CP owners."""

import torch
import torch.distributed as dist
from torch import Tensor

from ..planner.layout import Layout


def _indices(rows, hidden):
    return torch.tensor(rows, dtype=torch.long, device=hidden.device)


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, sends, receives, group):
        ctx.splits = (sends, receives)
        ctx.group = group
        output = hidden.new_empty((sum(receives), *hidden.shape[1:]))
        dist.all_to_all_single(output, hidden.contiguous(), receives, sends, group)
        return output

    @staticmethod
    def backward(ctx, grad):
        sends, receives = ctx.splits
        result = grad.new_empty((sum(sends), *grad.shape[1:]))
        dist.all_to_all_single(result, grad.contiguous(), sends, receives, ctx.group)
        return result, None, None, None


def relocate(
    hidden: Tensor,
    source: Layout,
    dest: Layout,
    rank: int = 0,
    group: dist.ProcessGroup | None = None,
) -> Tensor:
    """Select and redistribute distinct global rows. All ranks enter both exchanges."""
    world = len(source.parts)
    if len(dest.parts) != world or hidden.size(0) != len(source.parts[rank]):
        raise ValueError("layout sizes do not match the input shard")
    if source == dest:
        return hidden
    owners = {
        row: (owner, index)
        for owner, part in enumerate(source.parts)
        for index, row in enumerate(part)
    }
    send_indices = []
    sends = []
    receives = [0] * world
    order = []
    for target, part in enumerate(dest.parts):
        count = 0
        for index, row in enumerate(part):
            owner, slot = owners[row]
            if owner == rank:
                send_indices.append(slot)
                count += 1
            if target == rank:
                order.append((owner, index))
                receives[owner] += 1
        sends.append(count)
    payload = hidden.index_select(0, _indices(send_indices, hidden))
    if world == 1:
        return payload
    payload = _Exchange.apply(payload, sends, receives, group)
    # Peers deliver in source-rank order, preserving destination order per peer.
    inverse = [0] * len(order)
    for received, (_, local) in enumerate(sorted(order)):
        inverse[local] = received
    return payload.index_select(0, _indices(inverse, hidden))

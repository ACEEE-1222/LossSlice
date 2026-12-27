"""Map response masks to causal query positions without padding."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..planner.dependency import RowIds


@dataclass(frozen=True)
class TextRollout:
    offsets: RowIds
    query_rows: RowIds
    gold: Tensor
    destination: Tensor


def align_rollout(ids: Tensor, masks: Tensor) -> TextRollout:
    """Convert a jagged response mask to positions in the unpadded model sequence."""
    if not ids.is_nested or not masks.is_nested:
        raise ValueError("veRL inputs must retain input and response sample boundaries")
    pointers = ids.offsets().tolist()
    destinations: list[int] = []
    gold = []
    for begin, end, response in zip(pointers[:-1], pointers[1:], masks.unbind(), strict=True):
        reply_start = end - response.numel()
        if reply_start <= begin:
            raise ValueError("each response must have a nonempty causal input prefix")
        shifted = torch.where(response)[0] + reply_start
        gold.append(ids.values().index_select(0, shifted))
        destinations.extend((shifted - 1).tolist())
    if not destinations:
        raise ValueError("a learner microbatch must contain at least one action")
    return TextRollout(
        tuple(pointers),
        tuple(destinations),
        torch.cat(gold),
        ids.values().new_tensor(destinations),
    )

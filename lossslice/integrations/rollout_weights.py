"""Materialize rollout parameters in the receiver's BF16 precision."""

import torch
from torch.distributed.tensor import DTensor

GEMMA_PLE_WEIGHT = "model.language_model.embed_tokens_per_layer.weight"


def gather_bf16(parameter: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert a local DTensor shard before materializing its full tensor."""
    dtype = torch.bfloat16 if parameter.is_floating_point() else parameter.dtype
    payload = parameter.to(device=device, dtype=dtype, non_blocking=True)
    return payload.full_tensor() if isinstance(payload, DTensor) else payload

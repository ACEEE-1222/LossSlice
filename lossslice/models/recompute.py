"""Replay complete layers on every participating rank during backward."""

from collections.abc import Callable
from typing import ParamSpec, TypeVar

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

P = ParamSpec("P")
R = TypeVar("R")


def run_layer(enabled: bool, function: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    if enabled and torch.is_grad_enabled():
        # Unequal active row counts must not change the collective call order.
        with set_checkpoint_early_stop(False):
            return checkpoint(function, *args, use_reentrant=False, **kwargs)
    return function(*args, **kwargs)


def trim_layer_cuda_cache() -> None:
    """Return inactive allocator segments before a tightly provisioned layer."""
    gib = 1024**3
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if cached >= 4 * gib and torch.cuda.mem_get_info()[0] < 18 * gib:
        torch.cuda.empty_cache()

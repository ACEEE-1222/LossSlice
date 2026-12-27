"""Gather BF16 tiles and write them into the existing Gemma PLE table."""

from collections.abc import Iterator

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard

from .rollout_weights import GEMMA_PLE_WEIGHT

ROW_WEIGHTS = (GEMMA_PLE_WEIGHT, "model.language_model.embed_tokens.weight")
ROW_MARKER = ".lossslice_rows."
ROW_LOADER = __name__ + ".load_rows"
MAX_GATHER_BYTES = 672 * 1024**2


def gather_rows(parameter: DTensor, device: torch.device | int) -> Iterator[tuple[int, Tensor]]:
    """Yield rank-major tiles without building a full accelerator-side tensor."""
    if parameter.placements != (Shard(0),):
        raise ValueError("Gemma row sync requires a single row-sharded DTensor")
    rows, columns = parameter.shape
    group = parameter.device_mesh.get_group()
    world_size = dist.get_world_size(group)
    local = parameter.to_local()
    shard_rows, rem = divmod(rows, world_size)
    if rem or local.shape != (shard_rows, columns):
        raise ValueError("Gemma row sync requires equally sized contiguous row shards")
    stride = MAX_GATHER_BYTES // (world_size * columns * 2)
    if not stride:
        raise ValueError("even one row would exceed the bounded sync payload")
    for offset in range(0, shard_rows, stride):
        source = local[offset : offset + stride].to(
            device=device, dtype=torch.bfloat16, non_blocking=True
        )
        gathered = torch.empty(
            (world_size * source.size(0), columns), dtype=torch.bfloat16, device=source.device
        )
        dist.all_gather_into_tensor(gathered, source, group=group)
        yield offset, gathered.view(world_size, source.size(0), columns)
        del gathered, source


def copy_rows(target: Tensor, offset: int, values: Tensor) -> None:
    ranks, count, columns = values.shape
    shard_rows, remainder = divmod(target.size(0), ranks)
    if (
        remainder
        or columns != target.size(1)
        or not 0 <= offset < offset + count <= shard_rows
        or target.dtype != torch.bfloat16
        or values.dtype != target.dtype
    ):
        raise ValueError("invalid Gemma row payload or destination")
    for rank, block in enumerate(values.unbind()):
        first = rank * shard_rows + offset
        target[first : first + count].copy_(block)


@torch.no_grad()
def load_rows(model, weights) -> None:
    """SGLang custom loader for the row-only requests in a suspended rollout."""
    ((key, payload),) = weights
    name, separator, offset = key.rpartition(ROW_MARKER)
    if not separator or name not in ROW_WEIGHTS:
        raise ValueError("expected a Gemma row update")
    leaf = name.rsplit(".", 2)[-2] + ".weight"
    matches = [
        parameter
        for path, parameter in model.named_parameters()
        if path.endswith("." + leaf)
        and (path.startswith("language_model.") or path == "model." + leaf)
    ]
    if len(matches) != 1:
        raise ValueError("expected exactly one Gemma per-layer embedding destination")
    copy_rows(matches[0], int(offset), payload)


def gather_rows_to_cpu(parameter: DTensor, device: torch.device | int) -> Tensor:
    """Rebuild the HF export on rank zero without full-size GPU staging."""
    writer = dist.get_rank() == 0
    result = torch.empty(parameter.shape, dtype=torch.bfloat16) if writer else torch.empty(0)
    for offset, tile in gather_rows(parameter, device):
        if writer:
            copy_rows(result, offset, tile.cpu())
        del tile
    return result

"""Check the pinned CPU-to-GPU reduction with two visible CUDA devices."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from lossslice.ops.gradient_reduce import sum_replicated_gradients


def _worker(rank: int, path: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=2,
        init_method=(Path(path) / "rdzv").as_uri(),
        timeout=timedelta(seconds=45),
        device_id=torch.device("cuda", rank),
    )
    try:
        dense = nn.Parameter(torch.zeros(2, 3))
        dense.grad = torch.arange(6, dtype=torch.float32).reshape(3, 2).transpose(0, 1) + rank
        partial = nn.Parameter(torch.zeros(7))
        if rank == 0:
            partial.grad = torch.full((7,), 4.0)
        sum_replicated_gradients([dense, partial], dist.group.WORLD, divisor=2, buffer_bytes=8)
        expected = torch.arange(6, dtype=torch.float32).reshape(3, 2).transpose(0, 1) + 0.5
        torch.testing.assert_close(dense.grad, expected)
        torch.testing.assert_close(partial.grad, torch.full((7,), 2.0))
        assert not dense.grad.is_contiguous()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two visible CUDA devices")
def test_offloaded_nccl_buckets(tmp_path: Path) -> None:
    mp.spawn(_worker, args=(str(tmp_path),), nprocs=2, join=True)

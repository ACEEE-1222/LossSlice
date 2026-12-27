"""Bounded NCCL reduction for replicated gradients placed on the host by FSDP."""

from collections import defaultdict

import torch
import torch.distributed as dist
from torch import Tensor, nn


def local_tensor(tensor: Tensor) -> Tensor:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def collective_device(group: dist.ProcessGroup | None, fallback: torch.device) -> torch.device:
    if dist.is_initialized() and dist.get_backend(group) == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return fallback


class _TransferBucket:
    def __init__(self, count: int, device: torch.device, dtype: torch.dtype) -> None:
        self.host = torch.empty(count, dtype=dtype, pin_memory=device.type == "cuda")
        self.device = torch.empty(count, device=device, dtype=dtype)
        self.stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self.event = torch.cuda.Event() if self.stream is not None else None
        self.parts: list[tuple[Tensor, int]] = []
        self.used = 0
        self.pending = False

    def stage(self, tensor: Tensor) -> int:
        width = min(tensor.numel(), self.host.numel() - self.used)
        target = tensor[:width]
        self.parts.append((target, self.used))
        self.host[self.used : self.used + width].copy_(target)
        self.used += width
        return width

    def reduce(self, group: dist.ProcessGroup | None, divisor: int) -> None:
        if not self.used:
            return
        with torch.cuda.stream(self.stream):
            host, device = self.host[: self.used], self.device[: self.used]
            device.copy_(host, non_blocking=True)
            dist.all_reduce(device, group=group, async_op=True).wait()
            if divisor != 1:
                device.div_(divisor)
            host.copy_(device, non_blocking=True)
            if self.event is not None:
                self.event.record(self.stream)
        self.pending = True

    def drain(self) -> None:
        if not self.pending:
            return
        if self.event is not None:
            self.event.synchronize()
        for dest, offset in self.parts:
            dest.copy_(self.host[offset : offset + dest.numel()])
        self.parts.clear()
        self.used = 0
        self.pending = False


def _offloaded_sum(
    gradients: list[Tensor],
    group: dist.ProcessGroup | None,
    device: torch.device,
    divisor: int,
    buffer_bytes: int,
) -> None:
    by_dtype = defaultdict(list)
    for grad in gradients:
        by_dtype[grad.dtype].append(grad)
    for dtype, tensors in by_dtype.items():
        limit = buffer_bytes // tensors[0].element_size()
        buckets = [_TransferBucket(limit, device, dtype) for _ in range(2)]
        current = 0
        copybacks = []
        for tensor in tensors:
            contiguous = tensor if tensor.is_contiguous() else tensor.contiguous()
            if contiguous is not tensor:
                copybacks.append((tensor, contiguous))
            offset = 0
            flat = contiguous.view(-1)
            while offset < flat.numel():
                bucket = buckets[current]
                offset += bucket.stage(flat[offset:])
                if bucket.used == limit:
                    bucket.reduce(group, divisor)
                    current = 1 - current
                    buckets[current].drain()
        buckets[current].reduce(group, divisor)
        for bucket in buckets:
            bucket.drain()
        for tensor, contiguous in copybacks:
            tensor.copy_(contiguous)


@torch.no_grad()
def sum_replicated_gradients(
    parameters: list[nn.Parameter],
    group: dist.ProcessGroup | None,
    divisor: int,
    *,
    buffer_bytes: int = 128 << 20,
) -> None:
    """Sum present gradients and materialize rank-local holes before synchronization."""
    if not parameters:
        return
    device = collective_device(group, parameters[0].device)
    present = torch.tensor(
        [p.grad is not None for p in parameters], device=device, dtype=torch.int32
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group)
    native, offloaded = [], []
    for used, param in zip(present.tolist(), parameters, strict=True):
        if not used:
            continue
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        grad = local_tensor(param.grad)
        (native if grad.device == device else offloaded).append(grad)
    transfers = [(grad, dist.all_reduce(grad, group=group, async_op=True)) for grad in native]
    if offloaded:
        _offloaded_sum(offloaded, group, device, divisor, buffer_bytes)
    for grad, work in transfers:
        work.wait()
        if divisor != 1:
            grad.div_(divisor)

"""Global L2 clipping after CP summation and FSDP gradient reduction."""

from collections import defaultdict

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..ops.gradient_reduce import collective_device, local_tensor
from .runtime import Parallel


@torch.no_grad()
def clip_gradients(model: nn.Module, parallel: Parallel, limit: float) -> Tensor:
    """Count each parameter once, even when EP shards and CP replicas share a mesh."""
    shard_mesh = parallel.full_shard_mesh
    if shard_mesh is None and parallel.sharded and parallel.dp_world > 1:
        shard_mesh = parallel.dp_mesh
    if shard_mesh is None and not parallel.expert_parameters:
        if limit > 0:
            return nn.utils.clip_grad_norm_(model.parameters(), limit)
        return nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])

    # FSDP shards are unique. On a separate CP mesh only routed experts are unique.
    local = defaultdict(list)
    device = next(model.parameters()).device
    if parallel.cp_world > 1:
        device = collective_device(parallel.group, device)
    if shard_mesh is not None:
        device = collective_device(shard_mesh.get_group(), device)
    total = torch.zeros(2, device=device, dtype=torch.float64)
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        grad = local_tensor(param.grad)
        local[name in parallel.expert_parameters].append(grad)
    for expert, grads in local.items():
        total[int(expert)] = nn.utils.get_total_norm(grads).double().square().to(device)
    if parallel.full_shard_mesh is None and parallel.cp_world > 1 and parallel.expert_parameters:
        dist.all_reduce(total[1:], group=parallel.group)
    if shard_mesh is not None:
        dist.all_reduce(total, group=shard_mesh.get_group())
    norm = total.sum().sqrt()
    if limit > 0:
        factor = (limit / (norm + 1e-6)).clamp(max=1.0)
        for grads in local.values():
            torch._foreach_mul_(grads, factor.to(grads[0].device))
    return norm

"""A routed-expert owner hook for the Qwen3/GLM stacked HF expert interface."""

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .relocate import _Exchange

if TYPE_CHECKING:
    from ..config import Experiment
    from ..trainers.runtime import Parallel


class ExpertShard(nn.Module):
    """Dispatch selected tokens, compute only owned experts, and return routed outputs."""

    def __init__(self, experts: nn.Module, rank: int, world: int, group: dist.ProcessGroup) -> None:
        super().__init__()
        total = experts.gate_up_proj.size(0)
        if total % world:
            raise ValueError("routed experts must divide evenly across EP ranks")
        self.width = total // world
        self.world = world
        self.group = group
        self.act_fn = experts.act_fn
        lo, hi = rank * self.width, (rank + 1) * self.width
        self.gate_up_proj = nn.Parameter(experts.gate_up_proj[lo:hi].detach().clone())
        self.down_proj = nn.Parameter(experts.down_proj[lo:hi].detach().clone())

    def forward(self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        ids = top_k_index.flatten()
        dest = ids // self.width
        # Exchange token counts first so empty experts enter the same collectives.
        order = torch.argsort(dest, stable=True)
        send = torch.bincount(dest, minlength=self.world)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        sends, receives = send.tolist(), recv.tolist()
        local_ids = ids[order].remainder(self.width).contiguous()
        received_ids = ids.new_empty(sum(receives))
        dist.all_to_all_single(received_ids, local_ids, receives, sends, self.group)
        top_k = top_k_index.size(-1)
        input_slots = (
            hidden_states[:, None].expand(-1, top_k, -1).reshape(-1, hidden_states.size(1))
        )
        inputs = _Exchange.apply(input_slots.index_select(0, order), sends, receives, self.group)
        # The gather saves indices and shape, so the expanded dispatch input can be released here.
        del input_slots
        # Empty owners still need zero gradients for consistent optimizer state and decay.
        empty_path = self.gate_up_proj.flatten()[0] * 0 + self.down_proj.flatten()[0] * 0
        outputs = inputs * 0 + empty_path.to(inputs.dtype)
        for expert in range(self.width):
            where = torch.where(received_ids == expert)[0]
            if where.numel():
                gate, up = F.linear(inputs[where], self.gate_up_proj[expert]).chunk(2, -1)
                y = F.linear(self.act_fn(gate) * up, self.down_proj[expert])
                # Each received slot belongs to exactly one expert.
                outputs.index_copy_(0, where, y)
        # The reverse dispatch returns a permutation of distinct routing slots.
        # Restore their original order before summation to avoid scatter atomics.
        returned = _Exchange.apply(outputs, receives, sends, self.group)
        weighted = (returned * top_k_weights.flatten()[order, None]).to(hidden_states.dtype)
        slots = torch.empty_like(weighted).index_copy_(0, order, weighted)
        return slots.reshape(hidden_states.size(0), top_k, hidden_states.size(1)).sum(dim=1)


def shard_experts(model: nn.Module, cfg: "Experiment", parallel: "Parallel") -> nn.Module:
    """Place expert shards along the CP dimension. Shared experts remain replicated."""
    if cfg.ep == 1:
        return model
    if cfg.ep != parallel.cp_world:
        raise ValueError("this HF routing hook shares its EP group with the CP mesh")
    converted = 0
    for layer in model.model.model.layers:
        mlp = layer.mlp
        if hasattr(mlp, "experts"):
            mlp.experts = ExpertShard(mlp.experts, parallel.cp_rank, cfg.ep, parallel.group)
            converted += 1
    if not converted:
        raise ValueError("no routed expert modules found")
    return model

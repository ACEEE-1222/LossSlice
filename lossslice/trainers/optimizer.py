"""AdamW for sharded FP32 master weights under a bounded memory budget."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn

from ..ops.gradient_reduce import local_tensor


class CompactAdamW(torch.optim.Optimizer):
    """Keep BF16 optimizer moments while applying updates in FP32.

    Slots match local FSDP shards. Use for throughput measurements under constrained
    memory and report the state precision with the resulting timing. CPU-resident
    moments can be streamed per chunk without moving master weights or gradients.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float,
        chunk: int = 1 << 20,
        *,
        moments_on_cpu: bool = False,
    ) -> None:
        if chunk < 1:
            raise ValueError("optimizer chunks must be positive")
        defaults = {"lr": lr, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
        super().__init__(params, defaults)
        self.chunk = chunk
        self.moments_on_cpu = moments_on_cpu

    @torch.no_grad()
    def step(self, closure=None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                weight, grad = local_tensor(parameter), local_tensor(parameter.grad)
                if weight.dtype != torch.float32 or grad.dtype != torch.float32:
                    raise ValueError("compact AdamW requires FP32 weights and gradients")
                if not weight.is_contiguous():
                    raise ValueError("the local master shard must be contiguous")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros(
                        weight.numel(),
                        dtype=torch.bfloat16,
                        device="cpu" if self.moments_on_cpu else weight.device,
                    )
                    state["exp_avg_sq"] = torch.zeros_like(state["exp_avg"])
                elif self.moments_on_cpu:
                    # The generic optimizer loader can map saved moments onto the parameter device.
                    for key in ("exp_avg", "exp_avg_sq"):
                        state[key] = state[key].to(device="cpu", dtype=torch.bfloat16)
                state["step"] += 1
                correction1 = 1 - beta1 ** state["step"]
                correction2 = (1 - beta2 ** state["step"]) ** 0.5
                weight.mul_(1 - group["lr"] * group["weight_decay"])
                for w, g, first, second in zip(
                    weight.view(-1).split(self.chunk),
                    grad.reshape(-1).split(self.chunk),
                    state["exp_avg"].split(self.chunk),
                    state["exp_avg_sq"].split(self.chunk),
                    strict=True,
                ):
                    m = first.to(device=w.device, dtype=torch.float32)
                    v = second.to(device=w.device, dtype=torch.float32)
                    m.mul_(beta1).add_(g, alpha=1 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                    denom = v.sqrt().div_(correction2).add_(group["eps"])
                    w.addcdiv_(m, denom, value=-group["lr"] / correction1)
                    first.copy_(m)
                    second.copy_(v)
        return loss

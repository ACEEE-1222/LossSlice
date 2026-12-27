"""Counterfactual measurements on one exact checkpoint and one frozen rollout batch."""

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..eval.boundary_probe import TOOL_BUCKETS, boundary_sums
from ..ops.gradient_reduce import local_tensor
from .gradients import clip_gradients
from .moe_learner import FrozenScores, Strategy, objective
from .runtime import Packed, Parallel


def _targets(batch: Packed, parallel: Parallel) -> tuple[Tensor, Tensor, Tensor]:
    labels = {}
    for start, sample in zip(batch.offsets[:-1], batch.samples, strict=True):
        for bucket in sample["post_tool_targets"].values():
            labels.update({start + int(action) - 1: offset for action, offset in bucket})
    owned = batch.indices(parallel, True)
    absolute = [batch.targets[i] for i in owned.tolist()]
    local = [i for i, row in enumerate(absolute) if row in labels]
    i = owned.new_tensor(local)
    return i, batch.gold[owned[i]], owned.new_tensor([labels[absolute[j]] for j in local])


@torch.no_grad()
def replay_buckets(
    policy: nn.Module,
    batch: Packed,
    parallel: Parallel,
    strategies: dict[str, Strategy],
) -> dict:
    local, gold, offsets = _targets(batch, parallel)

    def logits(strategy: Strategy) -> Tensor:
        return policy(
            batch,
            parallel,
            mode=strategy.mode,
            balance=True,
            replay_radius=strategy.radius,
            logits=True,
            logit_indices=local,
        )

    reference = logits(strategies["Exact"])
    results = {}
    for name, strategy in strategies.items():
        candidate = reference if name == "Exact" else logits(strategy)
        total = boundary_sums(reference, candidate, gold, offsets)
        dist.all_reduce(total, group=parallel.group)
        results[name] = {
            label: {
                "count": int(n),
                "kl_vs_exact": kl / n,
                "nll_diff": nll / n,
                "prob_ratio_gt_2x_frac": up / n,
                "two_sided_2x_frac": two_sided / n,
                "top1_flip_rate": flip / n,
            }
            for (label, _, _), (n, kl, nll, up, two_sided, flip) in zip(
                TOOL_BUCKETS, total.tolist(), strict=True
            )
            if n
        }
    return results


def _differentiate(
    policy: nn.Module,
    batch: Packed,
    parallel: Parallel,
    strategy: Strategy,
    fixed: FrozenScores,
) -> tuple[Tensor, dict]:
    policy.zero_grad(set_to_none=True)
    active = batch.indices(parallel, True)
    logprob = strategy.evaluate(policy, batch, parallel)
    values, metrics = objective(logprob, active, fixed)
    loss = values.sum() / len(batch.targets)
    loss.backward()
    parallel.reduce_gradients(policy)
    return logprob.detach(), {
        "loss": parallel.mean_metrics(loss).item(),
        "clip_fraction": parallel.mean_metrics(metrics["clip_fraction"]).item()
        / len(batch.targets),
    }


@torch.no_grad()
def _cosine(policy: nn.Module, parallel: Parallel, exact: dict[str, Tensor]) -> float:
    total = torch.zeros(3, device="cuda", dtype=torch.float64)
    for name, parameter in policy.named_parameters():
        if (parameter.grad is None) != (name not in exact):
            raise RuntimeError(f"gradient coverage changed for {name}")
        if name not in exact or (parallel.cp_rank and name not in parallel.expert_parameters):
            continue
        revised = local_tensor(parameter.grad)
        for a, b in zip(
            exact[name].flatten().split(1 << 20), revised.flatten().split(1 << 20), strict=True
        ):
            a = a.to(b.device)
            total += torch.stack((a.dot(b), a.dot(a), b.dot(b))).double()
    dist.all_reduce(total, group=parallel.group)
    dot, left, right = total.tolist()
    if not left or not right:
        raise ValueError("frozen rollout gradient cosine is undefined")
    return dot / (left * right) ** 0.5


def compare_and_update(
    policy: nn.Module,
    batch: Packed,
    parallel: Parallel,
    optimizer: torch.optim.Optimizer,
    fixed: FrozenScores,
    strategies: dict[str, Strategy],
) -> dict:
    """Update only the exact trajectory after reading every candidate at the same state."""
    policy.eval()
    buckets = replay_buckets(policy, batch, parallel, strategies)
    policy.train()
    baseline, reference = _differentiate(policy, batch, parallel, strategies["Exact"], fixed)
    saved = {
        name: local_tensor(param.grad).detach().to(device="cpu", copy=True)
        for name, param in policy.named_parameters()
        if param.grad is not None
    }
    result = {}
    for name, strategy in strategies.items():
        if name == "Exact":
            candidate, measurements, cosine = baseline, reference, 1.0
        else:
            candidate, measurements = _differentiate(policy, batch, parallel, strategy, fixed)
            cosine = _cosine(policy, parallel, saved)
        difference = (candidate - baseline).abs()
        maximum = difference.max() if difference.numel() else difference.new_zeros(())
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=parallel.group)
        totals = buckets[name].values()
        observations = sum(row["count"] for row in totals)
        if not observations:
            raise ValueError("no supervised row was observed after native tool responses")
        result[name] = {
            "policy_kl_vs_exact": sum(row["kl_vs_exact"] * row["count"] for row in totals)
            / observations,
            "surrogate_loss_diff": measurements["loss"] - reference["loss"],
            "clip_fraction": measurements["clip_fraction"],
            "grad_cosine_sim_vs_exact": cosine,
            "max_logprob_diff": maximum.item(),
            "full_distribution_probe_rows": observations,
        }
    for name, parameter in policy.named_parameters():
        if name in saved:
            local_tensor(parameter.grad).copy_(saved[name])
    clip_gradients(policy, parallel, 1.0)
    optimizer.step()
    return result

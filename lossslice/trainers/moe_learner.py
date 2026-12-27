"""SFT and frozen GRPO steps with the same sharded policy and phase timers."""

from dataclasses import dataclass
from time import perf_counter

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..planner.dependency import Mode, reader_plan
from ..planner.layout import balanced, by_owner
from .gradients import clip_gradients
from .runtime import Packed, Parallel
from .telemetry import PhaseTrace


@dataclass(frozen=True)
class Strategy:
    mode: Mode
    balance: bool = False
    radius: int | None = None
    prefix: int = 0

    def evaluate(self, model: nn.Module, batch: Packed, parallel: Parallel) -> Tensor:
        return model(
            batch,
            parallel,
            mode=self.mode,
            balance=self.balance,
            replay_radius=self.radius,
            prefix_length=self.prefix,
        )


@dataclass(frozen=True)
class FrozenScores:
    old: Tensor
    reference: Tensor
    advantage: Tensor
    old_seconds: float
    ref_seconds: float


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _score(
    policy: nn.Module,
    batch: Packed,
    parallel: Parallel,
    strategy: Strategy,
) -> tuple[Tensor, float]:
    device = batch.ids.device
    _sync(device)
    begin = perf_counter()
    values = strategy.evaluate(policy, batch, parallel)
    owned = batch.indices(parallel, strategy.balance)
    answer = values.new_zeros(len(batch.targets)).index_copy_(0, owned, values)
    if parallel.cp_world > 1:
        dist.all_reduce(answer, group=parallel.group)
    _sync(device)
    return answer, perf_counter() - begin


def score_frozen(
    policy: nn.Module,
    batch: Packed,
    parallel: Parallel,
    strategy: Strategy,
    advantage: Tensor,
    *,
    exact_reference: bool = False,
    reference: nn.Module | None = None,
) -> FrozenScores:
    """Time two real scoring passes on identical inputs before any learner update."""
    if advantage.shape != (len(batch.targets),):
        raise ValueError("advantages must align with the packed target rows")
    scoring = Strategy("full") if exact_reference else strategy
    old, old_s = _score(policy, batch, parallel, scoring)
    # If ref equals the initial actor snapshot, reuse its weights but measure
    # the reference forward independently from the behavior forward.
    ref, ref_s = _score(reference if reference is not None else policy, batch, parallel, scoring)
    return FrozenScores(old, ref, advantage, old_s, ref_s)


def objective(
    logprob: Tensor,
    owned: Tensor,
    frozen: FrozenScores | None,
    beta: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    if frozen is None:
        return -logprob, {}
    ratio = (logprob - frozen.old[owned]).exp()
    clipped = ratio.clamp(0.8, 1.28)
    advantage = frozen.advantage[owned]
    delta = frozen.reference[owned] - logprob
    kl = delta.expm1() - delta
    values = -torch.minimum(ratio * advantage, clipped * advantage) + beta * kl
    return values, {
        "kl_to_frozen_reference": kl.detach().sum(),
        "clip_fraction": (ratio.detach() != clipped.detach()).float().sum(),
    }


def _row_metrics(
    batch: Packed,
    radii: tuple[int, ...],
    strategy: Strategy,
    parallel: Parallel,
) -> dict:
    plan = reader_plan(
        batch.targets,
        batch.offsets,
        radii,
        mode=strategy.mode,
        replay_radius=strategy.radius,
    )
    suffix = reader_plan(batch.targets, batch.offsets, radii, mode="suffix")
    active = sum(map(len, plan.rows[1:])) / len(radii)
    suffix_rows = sum(map(len, suffix.rows[1:])) / len(radii)
    length = len(batch.ids)
    width = (length + parallel.cp_world - 1) // parallel.cp_world
    targets = plan.rows[-1]
    average = len(targets) / parallel.cp_world
    before = max(by_owner(targets, width, parallel.cp_world).counts) / average
    after = (
        max(balanced(targets, parallel.cp_world).counts) / average if strategy.balance else before
    )
    replay = max(0.0, active - len(batch.targets)) if strategy.radius is not None else 0.0
    return {
        "seq_len": length,
        "active_rows": active,
        "active_ratio": active / length,
        "suffix_ratio": suffix_rows / length,
        "replay_rows": replay,
        "replay_ratio": replay / length,
        "cp_imbalance_before": before,
        "cp_imbalance_after": after,
    }


def train_step(
    policy: nn.Module,
    batch: Packed,
    parallel: Parallel,
    optimizer: torch.optim.Optimizer,
    strategy: Strategy,
    *,
    frozen: FrozenScores | None = None,
    beta: float = 0.0,
) -> dict:
    """Run one update. Score forward times are reported separately from optimizer time."""
    device = batch.ids.device
    gpu = device.type == "cuda"
    _sync(device)
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        previous = torch.cuda.memory_stats(device)["num_alloc_retries"]
    begin = perf_counter()
    counts = torch.tensor([len(batch.ids), len(batch.targets)], device=device, dtype=torch.float64)
    if parallel.dp_world > 1:
        dist.all_reduce(counts, group=parallel.dp_mesh.get_group())
    inputs, targets = counts.tolist()
    data_s = perf_counter() - begin
    optimizer.zero_grad(set_to_none=True)
    trace = PhaseTrace(device)
    policy.adapter.step_trace = trace
    try:
        trace.mark("forward")
        logprob = strategy.evaluate(policy, batch, parallel)
        scores, extras = objective(logprob, batch.indices(parallel, strategy.balance), frozen, beta)
        loss = scores.sum() * (parallel.dp_world / targets)
        # FSDP keeps the mean over the full mesh, while CP contributes a sum.
        backward_loss = loss if parallel.full_shard_mesh is None else loss * parallel.cp_world
        backward_loss.backward()
        trace.mark("backward_end")
    finally:
        policy.adapter.step_trace = None
    _sync(device)
    cp_start = perf_counter()
    parallel.reduce_gradients(policy)
    _sync(device)
    cp_seconds = perf_counter() - cp_start
    norm = clip_gradients(policy, parallel, 1.0)
    _sync(device)
    start_optimizer = perf_counter()
    optimizer.step()
    _sync(device)
    optimizer_seconds = perf_counter() - start_optimizer

    stats = torch.tensor(
        [
            perf_counter() - begin,
            cp_seconds,
            optimizer_seconds,
            torch.cuda.max_memory_allocated(device) if gpu else 0,
            torch.cuda.max_memory_reserved(device) if gpu else 0,
            torch.cuda.memory_stats(device)["num_alloc_retries"] - previous if gpu else 0,
        ],
        device=device,
        dtype=torch.float64,
    )
    if dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    seconds, cp_seconds, optimizer_seconds, allocated, reserved, retries = stats.tolist()
    extra_stats = {
        name: parallel.mean_metrics(value).item() * parallel.dp_world / targets
        for name, value in extras.items()
    }
    return {
        **trace.decoder_metrics(),
        **_row_metrics(batch, policy.adapter.radii, strategy, parallel),
        **extra_stats,
        "t_data_wait_s": data_s,
        "t_step_total_s": seconds,
        "t_cp_grad_sync_s": cp_seconds,
        "t_grad_sync_s": cp_seconds,
        "t_optim_s": optimizer_seconds,
        "peak_alloc_gib": allocated / 2**30,
        "peak_reserved_gib": reserved / 2**30,
        "alloc_retries": int(retries),
        "train_loss": parallel.mean_metrics(loss).item(),
        "grad_norm": norm.item(),
        "global_tokens": int(inputs),
        "global_target_tokens": int(targets),
        "tokens_per_s": inputs / seconds,
        "active_tokens_per_s": targets / seconds,
        "lr": optimizer.param_groups[0]["lr"],
        "fsdp_dp_reduce_counted_in_backward": True,
    }

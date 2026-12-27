"""Fixed-rollout GRPO and clipped actor/critic PPO updates."""

from copy import deepcopy
from dataclasses import replace
from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.distributed import all_reduce

from ..config import Experiment
from ..planner.dependency import reader_plan
from ..planner.schedule_2d import ARMS, MeasuredCosts, choose_arm, group_work
from .examples import records
from .gradients import clip_gradients
from .runtime import (
    ModelFactory,
    Packed,
    Parallel,
    batches,
    emit,
    hidden_rows,
    load_model,
    strategy,
)
from .sft import active_fraction, selected_logprobs, step_clock, step_resources


def scheduling(
    net: nn.Module, batch: Packed, cfg: Experiment, arm: str, replay: str
) -> tuple[str, int, str]:
    if arm != "auto":
        return arm, 0, arm
    lengths = tuple(b - a for a, b in pairwise(batch.offsets))
    mode, radius, _ = strategy("balanced", replay)
    radii = getattr(net, "radii", (0,))
    plans = tuple(
        reader_plan(
            tuple(t - a for t in batch.targets if a <= t < b),
            (0, b - a),
            radii,
            mode=mode,
            replay_radius=radius,
        )
        for a, b in pairwise(batch.offsets)
    )
    if cfg.prefix and any(
        row["input_ids"][: cfg.prefix] != batch.samples[0]["input_ids"][: cfg.prefix]
        for row in batch.samples
    ):
        raise ValueError("scheduler common-prefix tokens differ")
    work = {a: group_work(lengths, cfg.prefix, plans, a) for a in ARMS}
    chosen = choose_arm(work, MeasuredCosts(*cfg.costs))
    return (
        "balanced" if chosen in {"span", "combined"} else "full",
        cfg.prefix if chosen in {"prefix", "combined"} else 0,
        chosen,
    )


def advantages(batch: Packed, name: str) -> Tensor:
    if name == "ppo" or all("advantages" in row for row in batch.samples):
        return batch.field("advantages")
    groups: dict[object, list[int]] = {}
    for i, row in enumerate(batch.samples):
        groups.setdefault(row["group_id"], []).append(i)
    values = {}
    for indices in groups.values():
        rewards = torch.tensor([batch.samples[i]["reward"] for i in indices], dtype=torch.float32)
        if len(indices) < 2:
            raise ValueError("GRPO needs at least two rollouts per prompt group")
        z = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
        values.update(zip(indices, z.tolist(), strict=True))
    return torch.tensor(
        [
            values[i]
            for i, row in enumerate(batch.samples)
            for label in row["labels"][1:]
            if label != -100
        ],
        device=batch.ids.device,
    )


def policy_step(
    cfg: Experiment,
    net: nn.Module,
    ref: nn.Module | None,
    opt: torch.optim.Optimizer,
    batch: Packed,
    parallel: Parallel,
    arm: str,
    family: str,
    replay: str,
    step: int,
) -> list[dict]:
    score_start = step_clock(cfg.device, reset=True)
    actual, prefix, scheduled = scheduling(net, batch, cfg, arm, replay)

    def policy(model: nn.Module, selection: str, pre: int) -> tuple[Tensor, Tensor, Tensor]:
        h, head, idx = hidden_rows(model, batch, selection, replay, parallel, prefix=pre)
        lp = selected_logprobs(h, head, batch.gold[idx], cfg.chunk)
        return lp, h, idx

    idx = batch.indices(parallel, actual == "balanced")
    reference_arm, reference_prefix = ("full", 0) if cfg.exact_reference else (actual, prefix)

    def score(source: nn.Module) -> Tensor:
        logits, _, src_idx = policy(source, reference_arm, reference_prefix)
        if parallel.cp_world == 1 or reference_arm == actual:
            return logits
        # Full and balanced runs can assign the same token to different ranks.
        packed = logits.new_zeros(len(batch.gold)).index_copy(0, src_idx, logits)
        all_reduce(packed, group=parallel.group)
        return packed[idx]

    with torch.no_grad():
        old = batch.field("old_logprob")[idx] if "old_logprob" in batch.samples[0] else None
        if old is None and (reference_arm, reference_prefix) != (actual, prefix):
            old = score(net)
        frozen = batch.field("ref_logprob")[idx] if ref is None else score(ref)
        adv = advantages(batch, cfg.task)[idx]
        if cfg.task == "ppo":
            returns = batch.field("returns")[idx]
            v_old = batch.field("old_value")[idx] if "old_value" in batch.samples[0] else None
    score_seconds, _ = step_resources(cfg.device, score_start)
    denom = parallel.denominator(len(batch.gold), batch.ids.device)
    logs = []
    for epoch in range(cfg.epochs):
        start = step_clock(cfg.device, reset=True)
        opt.zero_grad(set_to_none=True)
        lp, h, _ = policy(net, actual, prefix)
        if old is None:
            old = lp.detach()  # First actor pass also supplies the frozen behavior scores.
        ratio = (lp - old).exp()
        clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
        delta = frozen - lp
        kl = delta.expm1() - delta
        obj = -torch.minimum(ratio * adv, clipped * adv) + cfg.beta * kl
        if cfg.task == "ppo":
            value = net.value_head(h).squeeze(-1).float()
            if v_old is None:
                v_old = value.detach()
            vc = v_old + (value - v_old).clamp(-cfg.value_clip, cfg.value_clip)
            obj = obj + 0.5 * torch.maximum((value - returns).square(), (vc - returns).square())
        loss = obj.sum() / denom
        loss.backward()
        parallel.reduce_gradients(net)
        grad_norm = clip_gradients(net, parallel, cfg.grad_clip)
        opt.step()
        metrics = (
            torch.stack(
                (
                    obj.detach().sum(),
                    kl.detach().sum(),
                    ratio.detach().sum(),
                    (ratio.detach() != clipped.detach()).float().sum(),
                )
            )
            / denom
        )
        metrics = parallel.mean_metrics(metrics)
        seconds, peak = step_resources(cfg.device, start)
        record = dict(
            step=step,
            epoch=epoch,
            reuse_epochs=cfg.epochs,
            family=family,
            arm=arm,
            scheduled=scheduled,
            replay=replay,
            loss=metrics[0].item(),
            kl=metrics[1].item(),
            ratio=metrics[2].item(),
            clip_fraction=metrics[3].item(),
            active=active_fraction(net, batch, actual, replay),
            seconds=seconds,
            frozen_score_seconds=score_seconds if epoch == 0 else 0.0,
            peak_bytes=peak,
            grad_norm=grad_norm.item(),
        )
        emit(cfg, record)
        logs.append(record)
    return logs


def run_rl(
    cfg: Experiment, factory: ModelFactory = load_model, samples: list[dict] | None = None
) -> list[dict]:
    if cfg.task not in {"ppo", "grpo"}:
        raise ValueError("expected PPO or GRPO")
    rows = records(cfg.data, cfg) if samples is None else samples
    if cfg.reuse_epochs is not None:
        logs = []
        for count in cfg.reuse_epochs:
            logs.extend(run_rl(replace(cfg, epochs=count, reuse_epochs=None), factory, rows))
        return logs
    parallel = Parallel.setup(cfg)
    logs = []
    for family in cfg.families:
        for arm in cfg.arms:
            for replay in cfg.replay:
                torch.manual_seed(cfg.seed)
                actor = factory(cfg, family).eval()
                # Pre-scored references avoid a second copy of the policy checkpoint.
                has_ref = all("ref_logprob" in row for row in rows)
                ref = None if has_ref else deepcopy(actor).requires_grad_(False)
                if cfg.task == "ppo":
                    head = actor.model.lm_head if hasattr(actor, "model") else actor.lm_head
                    actor.value_head = nn.Linear(head.in_features, 1).to(head.weight)
                net = parallel.prepare(actor, cfg)
                if ref is not None:
                    ref = parallel.prepare(ref, cfg)
                opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
                for step, group in enumerate(batches(rows, cfg.group_size, cfg.steps, parallel)):
                    logs.extend(
                        policy_step(
                            cfg,
                            net,
                            ref,
                            opt,
                            Packed.build(group, cfg.device),
                            parallel,
                            arm,
                            family,
                            replay,
                            step,
                        )
                    )
                del net, actor, opt, ref
    return logs

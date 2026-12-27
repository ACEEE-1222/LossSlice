"""Packed supervised updates with normalized token loss and chunked projection."""

from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..config import Experiment
from ..planner.dependency import reader_plan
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


def selected_logprobs(hidden: Tensor, head: nn.Module, gold: Tensor, chunk: int) -> Tensor:
    def score(h: Tensor, y: Tensor) -> Tensor:
        return -F.cross_entropy(head(h).float(), y, reduction="none")

    # Recompute each vocabulary tile in backward instead of retaining all tile logits.
    return torch.cat(
        [
            checkpoint(score, h, y, use_reentrant=False)
            for h, y in zip(hidden.split(chunk), gold.split(chunk), strict=True)
        ]
    )


def step_clock(device: str, reset: bool = False) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
        if reset:
            torch.cuda.reset_peak_memory_stats()
    return perf_counter()


def step_resources(device: str, start: float) -> tuple[float, int]:
    elapsed = step_clock(device) - start
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    if torch.distributed.is_initialized():
        maxima = torch.tensor([elapsed, peak], dtype=torch.float64, device=device)
        torch.distributed.all_reduce(maxima, op=torch.distributed.ReduceOp.MAX)
        elapsed, peak = maxima.tolist()
    return elapsed, int(peak)


def active_fraction(model: nn.Module, batch: Packed, arm: str, replay: str) -> float:
    mode, radius, _ = strategy(arm, replay)
    radii = getattr(model, "radii", (0,))
    plan = reader_plan(batch.targets, batch.offsets, radii, mode=mode, replay_radius=radius)
    return sum(map(len, plan.rows[1:])) / (len(radii) * len(batch.ids))


def run_sft(
    cfg: Experiment, factory: ModelFactory = load_model, samples: list[dict] | None = None
) -> list[dict]:
    if cfg.task != "sft":
        raise ValueError("an SFT configuration is required")
    rows = records(cfg.data, cfg) if samples is None else samples
    parallel = Parallel.setup(cfg)
    logs = []
    for family in cfg.families:
        for arm in cfg.arms:
            for replay in cfg.replay:
                torch.manual_seed(cfg.seed)
                net = parallel.prepare(factory(cfg, family), cfg).train()
                opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
                for step, group in enumerate(batches(rows, cfg.group_size, cfg.steps, parallel)):
                    tick = step_clock(cfg.device, reset=True)
                    batch = Packed.build(group, cfg.device)
                    opt.zero_grad(set_to_none=True)
                    h, head, idx = hidden_rows(net, batch, arm, replay, parallel)
                    logp = selected_logprobs(h, head, batch.gold[idx], cfg.chunk)
                    loss = -logp.sum() / parallel.denominator(len(batch.gold), h.device)
                    loss.backward()
                    parallel.reduce_gradients(net)
                    grad_norm = clip_gradients(net, parallel, cfg.grad_clip)
                    opt.step()
                    value = parallel.mean_metrics(loss)
                    seconds, peak = step_resources(cfg.device, tick)
                    entry = dict(
                        step=step,
                        family=family,
                        arm=arm,
                        replay=replay,
                        loss=value.item(),
                        seconds=seconds,
                        peak_bytes=peak,
                        grad_norm=grad_norm.item(),
                        active=active_fraction(net, batch, arm, replay),
                    )
                    emit(cfg, entry)
                    logs.append(entry)
                del net, opt, h, head, loss
    return logs

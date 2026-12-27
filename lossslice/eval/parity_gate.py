"""Compare supervised FP32 logits and every named parameter gradient to full execution."""

import json
from dataclasses import replace
from math import isfinite, sqrt
from pathlib import Path

import torch

from ..config import Experiment
from ..trainers.examples import records
from ..trainers.runtime import (
    ModelFactory,
    Packed,
    Parallel,
    emit,
    hidden_rows,
    load_model,
)


def run_gate(
    cfg: Experiment,
    factory: ModelFactory = load_model,
    samples: list[dict] | None = None,
    tolerance: float = 1e-5,
) -> list[dict]:
    cfg = replace(cfg, dtype="float32", cp=1, ep=1, fsdp=False)
    data = records(cfg.data, cfg) if samples is None else samples
    batch = Packed.build(data[: cfg.group_size], cfg.device)
    reports = []
    for family in cfg.families:
        torch.manual_seed(cfg.seed)
        net = factory(cfg, family).to(device=cfg.device, dtype=torch.float32).eval()

        if cfg.task == "ppo":
            head = net.model.lm_head if hasattr(net, "model") else net.lm_head
            net.value_head = torch.nn.Linear(head.in_features, 1).to(head.weight)

        def capture(net: torch.nn.Module, arm: str, replay: str, old: torch.Tensor | None):
            net.zero_grad(set_to_none=True)
            h, head, idx = hidden_rows(net, batch, arm, replay, Parallel())
            logits = head(h).float()
            lp = logits.log_softmax(-1).gather(1, batch.gold[idx, None]).squeeze(1)
            values = None
            if cfg.task == "sft":
                objective = -lp.mean()
            else:
                from ..trainers.rl import advantages

                initial = old if cfg.exact_reference else lp.detach()
                baseline = batch.field("old_logprob") if "old_logprob" in data[0] else initial
                reference = batch.field("ref_logprob") if "ref_logprob" in data[0] else initial
                baseline = lp.detach() if baseline is None else baseline
                reference = lp.detach() if reference is None else reference
                adv = advantages(batch, cfg.task)
                ratio, delta = (lp - baseline).exp(), reference - lp
                limited = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                objective = (
                    -torch.minimum(ratio * adv, limited * adv) + cfg.beta * (delta.expm1() - delta)
                ).mean()
                if cfg.task == "ppo":
                    values = net.value_head(h).squeeze(-1)
                    frozen_v = (
                        batch.field("old_value") if "old_value" in data[0] else values.detach()
                    )
                    returns = batch.field("returns")
                    clipped = frozen_v + (values - frozen_v).clamp(-cfg.value_clip, cfg.value_clip)
                    objective = (
                        objective
                        + 0.5
                        * torch.maximum(
                            (values - returns).square(), (clipped - returns).square()
                        ).mean()
                    )
            objective.backward()
            return logits.detach(), lp.detach(), objective.detach()

        dense, old, full_loss = capture(net, "full", "exact", None)
        gradients = {
            n: p.grad.detach().cpu().clone() if p.grad is not None else None
            for n, p in net.named_parameters()
        }
        reference_norm = sqrt(
            sum(
                torch.linalg.vector_norm(grad).item() ** 2
                for grad in gradients.values()
                if grad is not None
            )
        )
        for arm in cfg.arms:
            for replay in cfg.replay:
                selected = "balanced" if arm == "auto" else arm
                logits, _, loss = capture(net, selected, replay, old)
                max_logit = float((dense - logits).abs().max())
                loss_diff = abs((loss - full_loss).item())
                max_grad, squared_error, missing = 0.0, 0.0, []
                for name, param in net.named_parameters():
                    gold = gradients[name]
                    if (gold is None) != (param.grad is None):
                        missing.append(name)
                    elif gold is not None:
                        delta = gold - param.grad.detach().cpu()
                        error = delta.abs().max().item()
                        squared_error += torch.linalg.vector_norm(delta).item() ** 2
                        max_grad = max(max_grad, error) if isfinite(error) else float("inf")
                error_norm = sqrt(squared_error)
                relative = (
                    error_norm / reference_norm
                    if reference_norm
                    else (0.0 if error_norm == 0.0 else float("inf"))
                )
                matched = max_logit < tolerance and max_grad < tolerance and not missing
                exact = replay == "exact" or family == "hysparse2" or selected in {"full", "suffix"}
                report = dict(
                    family=family,
                    task=cfg.task,
                    arm=arm,
                    replay=replay,
                    max_logit=max_logit if isfinite(max_logit) else None,
                    max_gradient=max_grad if isfinite(max_grad) else None,
                    max_abs_loss_diff=loss_diff if isfinite(loss_diff) else None,
                    rel_l2_grad_diff=relative if isfinite(relative) else None,
                    missing=missing,
                    exact_required=exact,
                    passed=matched,
                    tolerance=tolerance,
                )
                emit(cfg, report)
                reports.append(report)
    return reports


def verified_gate(path: Path, family: str) -> dict:
    payload = json.loads(path.read_text())
    rows = payload if isinstance(payload, list) else payload.get("reports", [payload])
    reports = [row for row in rows if row["family"] == family and row.get("exact_required", True)]
    if not reports or any(
        row.get("passed") is False
        or row.get("missing_grad_names")
        or row.get("missing")
        or row.get("partitions_with_missing_gradients")
        or row.get("max_abs_loss_diff") is None
        or row.get("rel_l2_grad_diff") is None
        or not 0 <= row["max_abs_loss_diff"] < 1e-5
        or not 0 <= row["rel_l2_grad_diff"] < 2e-4
        for row in reports
    ):
        raise ValueError(f"checkpoint gate failed for {family}")
    return {"passed": True, "scope": "real-checkpoint frozen panel", "reports": reports}

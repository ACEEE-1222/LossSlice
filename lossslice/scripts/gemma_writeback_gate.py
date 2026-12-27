"""Controlled-writeback CPU FP32 gate including flat vs tapered finite replay."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy, linear

from ..models.gemma4 import Gemma4Adapter
from ..models.gemma_writeback import install
from ..planner.dependency import reader_plan
from .depth_gate import compare


def tiny(alpha, radius=127):
    from transformers import Gemma4TextConfig, Gemma4TextModel

    cfg = Gemma4TextConfig(
        vocab_size=73,
        vocab_size_per_layer_input=73,
        hidden_size=32,
        hidden_size_per_layer_input=8,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        num_hidden_layers=24,
        num_kv_shared_layers=18,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 4,
        sliding_window=512,
    )
    cfg._attn_implementation = "sdpa"
    model = Gemma4Adapter(Gemma4TextModel(cfg).float().train())
    return install(model, alpha, radius)


def audit(alpha, radius=127):
    torch.manual_seed(612)
    model = tiny(alpha, radius)
    offsets = (0, 34, 202, 212, 451)
    targets = (2, 20, 21, 80, 98, 175, 330, 340, 341, 430, 440)
    ids = torch.randint(0, 73, (offsets[-1],))
    gold = ids[[i + 1 for i in targets]]

    def grad(name, budget=None, checkpointing=True):
        model.zero_grad(set_to_none=True)
        model.activation_checkpointing = checkpointing
        h = model(ids, offsets, targets, mode=name, replay_radius=budget)
        loss = cross_entropy(linear(h, model.core.embed_tokens.weight), gold)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        if missing:
            raise RuntimeError(missing)
        return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters()}, []

    ref = grad("full", checkpointing=False)
    results = {mode: compare(ref, grad(mode)) for mode in ("full", "tight_span", "exact")}
    for b in (0, 32, 128):
        results[f"B{b}"] = compare(grad("flat", b, False), grad("replay", b))
    plan = reader_plan((2700,), (0, 2701), model.radii)
    assert len(plan.rows[0]) == 1 + 15 * radius
    return dict(
        alpha=alpha,
        radius=radius,
        radii=model.radii,
        scope="toy Gemma, 6+18 layers, 15 local, 3 global, mixed packed offsets",
        gradient_comparisons=results,
        aperture=len(plan.rows[0]) - 1,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    results = [audit(alpha, radius) for alpha in (1.0, 0.5) for radius in (3, 127)]
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for row in results:
        summary = row["gradient_comparisons"]
        print(
            row["alpha"],
            row["radius"],
            max(m["abs_loss_diff"] for m in summary.values()),
            max(m["rel_l2_grad_diff"] for m in summary.values()),
        )


if __name__ == "__main__":
    main()

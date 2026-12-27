"""FP32 full-gradient and recomputation gate for weight-tied Gemma and Qwen."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ..models.depth import inactive_readers, set_passes
from ..models.gemma4 import Gemma4Adapter
from ..models.qwen3 import Qwen3Adapter


def tiny(family):
    from transformers import (
        Gemma4TextConfig,
        Gemma4TextModel,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    common = dict(
        vocab_size=71,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    if family == "gemma4":
        cfg = Gemma4TextConfig(
            **common,
            vocab_size_per_layer_input=71,
            hidden_size_per_layer_input=8,
            num_hidden_layers=4,
            num_kv_shared_layers=2,
            global_head_dim=8,
            layer_types=["sliding_attention", "full_attention"] * 2,
            sliding_window=5,
        )
        cfg._attn_implementation = "sdpa"
        return Gemma4Adapter(Gemma4TextModel(cfg))
    cfg = Qwen3MoeConfig(
        **common,
        num_hidden_layers=8,
        tie_word_embeddings=False,
        moe_intermediate_size=24,
        num_experts_per_tok=2,
        num_experts=4,
    )
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"
    return Qwen3Adapter(Qwen3MoeForCausalLM(cfg), family)


def grad(model, ids, offsets, targets, mode, radius, checkpointing):
    model.zero_grad(set_to_none=True)
    model.activation_checkpointing = checkpointing
    if isinstance(model, Gemma4Adapter):
        h = model(ids, offsets, targets, mode=mode)
        logits = F.linear(h, model.core.embed_tokens.weight)
    else:
        logits = model(ids, offsets, targets, mode=mode, replay_radius=radius)
    loss = F.cross_entropy(logits, ids[list(t + 1 for t in targets)])
    loss.backward()
    gradients = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }
    missing = set(dict(model.named_parameters())) - set(gradients)
    bypass = set() if isinstance(model, Gemma4Adapter) else inactive_readers(model)
    if missing != bypass:
        raise RuntimeError(f"unexpected parameter coverage {missing ^ bypass}")
    return loss.item(), gradients, sorted(bypass)


def compare(ref, test):
    a, g, skip = ref
    b, h, other = test
    assert g.keys() == h.keys() and skip == other
    sqerr = sum((g[n].double() - h[n]).square().sum().item() for n in g)
    norm = sum(t.double().square().sum().item() for t in g.values())
    error = (sqerr / norm) ** 0.5
    if not abs(a - b) < 1e-5 or not error < 2e-4:
        raise ValueError((a, b, error))
    return dict(
        reference_loss=a,
        loss=b,
        abs_loss_diff=abs(a - b),
        rel_l2_grad_diff=error,
        tensors_checked=len(g),
        missing_gradients=0,
        structural_bypass=skip,
    )


def check(family, p, r):
    torch.manual_seed(622)
    model = tiny(family).train().float()
    set_passes(model, p, r)
    n = 325 if family == "deepseek_v41" else 63
    ids = torch.randint(0, 71, (n,))
    offsets = (0, 22, n)
    targets = (4, 6, 7, 10, 35, n - 8, n - 7, n - 4)
    task = (model, ids, offsets, targets)
    ref = grad(*task, "full", None, False)
    metrics = {
        mode: compare(ref, grad(*task, mode, None, True))
        for mode in ("full", "tight_span", "exact")
    }
    if family == "deepseek_v41":
        metrics["flat_inf"] = compare(ref, grad(*task, "flat", None, True))
        for radius in (0, 16, 32, 64, 128, 256, 512) if r == 1 else (128,):
            baseline = grad(*task, "flat", radius, False)
            metrics[f"B{radius}"] = compare(baseline, grad(*task, "replay", radius, True))
            metrics[f"Reuse{radius}"] = compare(baseline, grad(*task, "saturated", radius, True))
    return dict(family=family, producer=p, reader=r, comparisons=metrics)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    results = []
    for family in ("gemma4", "hysparse2", "deepseek_v41"):
        pairs = [(1, 1), (1, 2), (1, 3)]
        if family != "deepseek_v41":
            pairs += [(2, 1), (3, 1)]
        for p, r in pairs:
            row = check(family, p, r)
            results.append(row)
            print(family, p, r, row["comparisons"]["exact"]["rel_l2_grad_diff"], flush=True)
    args.out.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Real-weight CPU parity on a deterministic packed, multi-gap input."""

import argparse
import json
from pathlib import Path

import torch

from ..config import Experiment
from ..models.loader import ShardedPolicy
from ..trainers.pack_plan import file_sha
from ..trainers.runtime import Packed, Parallel, load_model
from ..trainers.telemetry import write_json


def compare(net, reference):
    if reference is None:
        if any(p.grad is None for p in net.parameters()):
            raise ValueError("missing Full gradients")
        return {name: p.grad.detach() for name, p in net.named_parameters()}
    scale = error = worst = 0.0
    missed = []
    for name, param in net.named_parameters():
        if param.grad is None:
            missed.append(name)
            continue
        ref = reference[name].reshape(-1)
        for start in range(0, ref.numel(), 1 << 22):
            a = ref[start : start + (1 << 22)].double()
            diff = param.grad.reshape(-1)[start : start + a.numel()].double() - a
            error += diff.square().sum().item()
            scale += a.square().sum().item()
            worst = max(worst, diff.abs().max().item())
    return dict(
        tensors_checked=len(reference) - len(missed),
        missing_gradients=missed,
        rel_l2_grad_diff=(error / scale) ** 0.5,
        max_abs_grad_diff=worst,
    )


def probe_batch(samples):
    rows = []
    for sample in samples[:2]:
        ids = sample["input_ids"][:160]
        if len(ids) != 160:
            raise ValueError("expected two 160-token prefixes")
        labels = [v if 9 <= i < 41 or 97 <= i < 129 else -100 for i, v in enumerate(ids)]
        rows.append(dict(input_ids=ids, labels=labels))
    return Packed.build(rows, "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261205)
    cfg = Experiment(
        "sft",
        "gemma4",
        args.checkpoint,
        str(args.panel),
        str(args.out),
        ["hysparse2"],
        ["full"],
        ["exact"],
        1,
        device="cpu",
        dtype="float32",
    )
    net = ShardedPolicy(load_model(cfg, "hysparse2"))
    net.train()
    batch = probe_batch(json.loads(args.panel.read_text()))
    proof = dict(
        scope="CPU FP32, native real weights, two 160-token prefixes, synthetic gaps",
        panel_sha256=file_sha(args.panel),
        tokens=len(batch.ids),
        labels=len(batch.targets),
        gradient_comparisons={},
    )
    ref = None
    for mode in ("full", "tight_span", "suffix", "exact"):
        net.zero_grad(set_to_none=True)
        torch.manual_seed(20261205)
        loss = -net(batch, Parallel(), mode=mode).mean()
        loss.backward()
        if ref is None:
            ref = compare(net, None)
            proof["full_loss"] = loss.item()
            print("full", len(ref), loss.item(), flush=True)
            continue
        row = compare(net, ref)
        row["max_abs_loss_diff"] = abs(loss.item() - proof["full_loss"])
        row["passed"] = (
            row["max_abs_loss_diff"] < 1e-5
            and row["rel_l2_grad_diff"] < 2e-4
            and row["tensors_checked"] == 623
            and not row["missing_gradients"]
        )
        proof["gradient_comparisons"][mode] = row
        print(mode, row, flush=True)
    write_json(args.out, proof)
    if not all(x["passed"] for x in proof["gradient_comparisons"].values()):
        raise SystemExit("FP32 parity failed")


if __name__ == "__main__":
    main()

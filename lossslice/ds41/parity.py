"""Find the first divergence between selected and full rows on the released model."""

import argparse
import os
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .experts import sync_grads
from .inputs import batch
from .runtime import report, setup


def pad(x, axis, size):
    if size < x.shape[axis]:
        raise ValueError((size, x.shape, axis))
    if size == x.shape[axis]:
        return x
    return F.pad(x, (0, 0) * (x.ndim - 1 - axis) + (0, size - x.shape[axis]))


def lock(fn, name, width):
    def matched(x, *args, **kwargs):
        dim = 0 if name in ("shared", "gate") else 1
        n = x.shape[dim]
        if name == "gate":
            mask, mesh = args
            weights, indices, aux = fn(pad(x, 0, width), pad(mask, 0, width), mesh)
            return weights[:n], indices[:n], aux
        result = fn(pad(x, dim, width), *args, **kwargs)
        if name == "hc":
            return type(result)(*(a[:, :n] for a in result))
        return result.narrow(dim, 0, n)

    return matched


@contextmanager
def matched_shapes(model, width, parts="all"):
    """Preserve Full GEMM sizes without restoring a single missing attention edge."""
    replaced = []

    def wrap(mod, name):
        if mod is None:
            return
        old = mod.forward
        mod.forward = lock(old, name, width)
        replaced.append((mod, old))

    for num, layer in enumerate(model.model.layers.values()):
        if num < 20:
            continue
        attn = layer.attn
        if parts in ("all", "out"):
            wrap(attn.wo_a, "out")
            wrap(attn.wo_b, "out")
        if parts in ("all", "in"):
            for mod in (attn.wq_a, attn.wq_b, attn.wkv):
                wrap(mod, "in")
            if attn.indexer is not None:
                wrap(attn.indexer.wq_b, "in")
                wrap(attn.indexer.weights_proj, "in")
        if parts == "all":
            wrap(layer.attn_hc, "hc")
            wrap(layer.ffn_hc, "hc")
            wrap(layer.ffn.gate, "gate")
            wrap(layer.ffn.shared_experts, "shared")
    try:
        yield
    finally:
        for mod, fn in replaced:
            mod.forward = fn


def divergence(a, b):
    kl = (a.exp() * (a - b)).sum(-1)
    agg = torch.stack((kl.double().sum(), kl.new_tensor(len(kl)).double()))
    dist.all_reduce(agg)
    return agg[0].item() / max(1, agg[1].item()), int(agg[1].item())


def by_layer(model, ep):
    rank = dist.get_rank()
    parts = []
    for layer in model.model.layers.values():
        selected = []
        for k, p in layer.named_parameters():
            if p.requires_grad and (not rank or (rank < ep and ".experts." in k)):
                selected.append(p.grad.flatten())
        parts.append(torch.cat(selected) if selected else torch.empty(0, device="cuda"))
    return parts


def inspect_grad(ref, grad):
    rows = torch.stack(
        [
            torch.stack([x.square().sum(), y.square().sum(), (x - y).square().sum()])
            for x, y in zip(ref, grad, strict=True)
        ]
    )
    dist.all_reduce(rows)
    a, b, e = rows.to(torch.float64).sum(0)
    changes = rows[:, 2] / e.clamp_min(1e-30)
    top = torch.topk(changes, 4)
    return dict(
        grad_l2=(e / a).sqrt().item(),
        cos=((a + b - e) / (2 * (a * b).sqrt())).item(),
        diff_layers=top.indices.tolist(),
        diff_mass=top.values.tolist(),
        producer_frac=changes[:20].sum().item(),
    )


def census(model, group):
    ep = dist.get_world_size(group)
    hist = torch.stack([layer.ffn.experts.histogram for layer in model.model.layers.values()])
    dist.all_reduce(hist, group=group)
    total = hist.sum(1)
    ratio = ep / total.float()
    base = hist.view(40, ep, -1).sum(-1).amax(-1) * ratio
    striped = hist.view(40, -1, ep).sum(1).amax(-1) * ratio
    indiv = hist.amax(1) * ratio
    if dist.get_rank(group) == 0:
        report(
            phase="hist",
            max_owner=base.max().item(),
            layer=base.argmax().item(),
            stripe_peak=striped.max().item(),
            single_expert=indiv.max().item(),
            largest_layers=base.topk(5).indices.tolist(),
        )
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep", type=int, default=32)
    p.add_argument("--cp", type=int, default=8)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--modes", nargs="+", default=["full", "full", "pad8", "exact", "out", "all", "b128"]
    )
    p.add_argument("--pad-expert", action="store_true")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    cg, eg, rg = setup(args.cp, args.ep)
    if args.strict:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    from .forward import run
    from .loader import load

    model = load(os.environ["DEEPSEEK_MODEL"], eg)
    data = batch(args.length, args.offset, cg)
    if args.pad_expert:
        with torch.no_grad():
            run(model, cg, data, "full")
        for num, layer in enumerate(model.model.layers.values()):
            if num >= 20:
                m = layer.ffn.experts
                m.capacity = m.expert_load + 96
    ref = None
    width = data.x.shape[1]
    for arm, mode in enumerate(args.modes):
        aligned = mode in ("out", "in", "all", "b128aligned")
        which = "all" if mode == "b128aligned" else mode
        what = ("b128" if mode == "b128aligned" else "exact") if aligned else mode
        report(phase="start", mode=mode)
        model.zero_grad(set_to_none=True)
        ctx = matched_shapes(model, width, which) if aligned else nullcontext()
        with ctx:
            loss, probs, _ = run(model, cg, data, what, probe=True)
            loss.backward()
        val = loss.detach().clone()
        dist.all_reduce(val)
        gn = sync_grads(model, rg, eg)
        g = by_layer(model, args.ep)
        if ref is None:
            assert mode == "full"
            ref = (g, probs)
            census(model, eg)
        kl, n = divergence(ref[1], probs)
        stats = inspect_grad(ref[0], g)
        overflow = sum(layer.ffn.experts.overflow_events for layer in model.model.layers.values())
        x = torch.tensor([overflow], device="cuda")
        dist.all_reduce(x)
        stats["shape_overflows"] = x.item()
        report(
            phase="parity",
            i=arm,
            mode=mode,
            length=args.length,
            nll=val.item(),
            kl=kl,
            n_post=n,
            gn=gn.item(),
            **stats,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Matched short SFT runs. Max-rank wall clock includes planning, EP, CP and AdamW."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .experts import sync_grads
from .inputs import batch, records, train_batches, validation_offset
from .runtime import check_params, report, setup


def flags():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--ep", type=int, default=64)
    p.add_argument("--cp", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--lengths", nargs="+", type=int, default=[8192])
    p.add_argument("--modes", nargs="+", default=["full", "tight", "exact", "b128"])
    p.add_argument("--cycle", type=int, default=0)
    p.add_argument("--paired", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--validate", type=int, default=0)
    p.add_argument("--accumulate", type=int, default=1)
    args = p.parse_args()
    if args.accumulate <= 0 or (args.accumulate > 1 and not args.paired):
        p.error("positive accumulation count required, use --paired for multiple batches")
    return args


def summarize(x):
    peak = torch.tensor(
        [x, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30],
        device="cuda",
        dtype=torch.float64,
    )
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return peak.tolist()


def local_counts(model, rows):
    routes = [layer.ffn.experts.last for layer in model.model.layers.values()]
    metrics = [sum(r[j] for r in block) for block in (routes[:20], routes[20:]) for j in (0, 1, 3)]
    return [*metrics, *rows]


def counters(counts, cp):
    local = [sum(col) for col in zip(*counts, strict=True)]
    sums = torch.tensor(local, device="cuda", dtype=torch.long)
    high = sums.clone()
    dist.all_reduce(sums)
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    totals, maxima = sums.tolist(), high.tolist()
    return dict(
        producer_assign=totals[0],
        producer_remote=totals[1],
        producer_offnode=totals[2],
        reader_assign=totals[3],
        reader_remote=totals[4],
        reader_offnode=totals[5],
        reader_rows=totals[6] // cp,
        physical=totals[7] // cp,
        busiest=maxima[7],
    )


def save(model, path, ep, step):
    r = dist.get_rank()
    if r < ep:
        params = {
            k: p.detach().cpu()
            for k, p in model.named_parameters()
            if p.requires_grad and (r == 0 or ".ffn.experts." in k)
        }
        path.mkdir(parents=True, exist_ok=True)
        name = path / f"rank{r:03d}.pt"
        assert not name.exists()
        tmp = name.with_suffix(".tmp")
        torch.save(dict(step=step, ep=ep, params=params), tmp)
        tmp.replace(name)
    dist.barrier()


@torch.no_grad()
def validate(model, cg, length, args, mode):
    from .forward import run

    dp = dist.get_world_size() // args.cp * args.accumulate
    first = validation_offset(length, dp, args.validate)
    if first < args.offset + (args.cycle or (args.steps + args.warmup)):
        raise ValueError("insufficient held-out trajectories")
    tot, n = 0, 0
    for step in range(first * args.accumulate, (first + args.validate) * args.accumulate):
        data = batch(length, step, cg)
        nll, _, _ = run(model, cg, data, "full")
        dist.all_reduce(nll)
        tot += nll.item() * data.count
        n += data.count
    return dict(
        phase="validation", train_mode=mode, eval_mode="full", length=length, nll=tot / n, n=n
    )


def emit(out, metric):
    if dist.get_rank() == 0:
        print(json.dumps(metric, allow_nan=False), flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(metric, allow_nan=False) + "\n")


def update(model, mode, length, args, groups, out, opt, i, microbatch):
    from .forward import run

    cg, eg, rg = groups
    params = [p for p in model.parameters() if p.requires_grad]
    dp = dist.get_world_size() // args.cp
    k = args.accumulate
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(2 * k + 2)]
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    torch.cuda.synchronize()
    start = time.monotonic()
    marks[0].record()
    blocks = train_batches(length, microbatch, cg, k)
    opt.zero_grad(set_to_none=True)
    counts, losses = [], []
    for j, data in enumerate(blocks):
        loss, _, rows = run(model, cg, data, mode)
        marks[2 * j + 1].record()
        loss.backward()
        marks[2 * j + 2].record()
        counts.append(local_counts(model, rows))
        losses.append(loss.detach())
        del loss
    norm = sync_grads(model, rg, eg)
    torch._foreach_mul_([p.grad for p in params], (1 / (norm.float() + 1e-6)).clamp_max(1))
    opt.step()
    marks[-1].record()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    wall, hbm, reserved = summarize(elapsed)
    value = losses[0] if k == 1 else torch.stack(losses).sum()
    dist.all_reduce(value)
    spans = [a.elapsed_time(b) for a, b in zip(marks[:-1], marks[1:], strict=True)]
    phases = torch.tensor(
        [sum(spans[:-1:2]), sum(spans[1:-1:2]), spans[-1]],
        device="cuda",
    )
    dist.all_reduce(phases, op=dist.ReduceOp.MAX)
    metric = dict(
        phase="step",
        length=length,
        mode=mode,
        ep=args.ep,
        cp=args.cp,
        dp=dp * k,
        dp_micro=dp,
        accumulate=k,
        i=i,
        warm=i < args.warmup,
        batch=microbatch,
        targets=blocks[0].count,
        wall=wall,
        hbm=hbm,
        reserved=reserved,
        nll=value.item(),
        gn=norm.item(),
        phase_max_ms=phases.tolist(),
        **counters(counts, args.cp),
    )
    if not torch.isfinite(norm).item():
        raise ValueError("nonfinite norm")
    emit(out, metric)


def finish(model, mode, length, args, cg, out):
    if args.save:
        save(model, out.parent / f"{length}-{mode}", args.ep, args.warmup + args.steps)
    if args.validate:
        emit(out, validate(model, cg, length, args, mode))


def train_one(model, mode, length, args, groups, out):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True, weight_decay=0)
    report(phase="start", mode=mode, length=length)
    records(length)
    torch.cuda.empty_cache()
    for i in range(args.steps + args.warmup):
        update(
            model,
            mode,
            length,
            args,
            groups,
            out,
            opt,
            i,
            args.offset + i % (args.cycle or (args.steps + args.warmup)),
        )
    finish(model, mode, length, args, groups[0], out)
    model.zero_grad(set_to_none=True)


def main():
    args = flags()
    groups = setup(args.cp, args.ep)
    folder = Path("runs") / args.tag
    out = folder / "timing.jsonl"
    if dist.get_rank() == 0:
        folder.mkdir(parents=True, exist_ok=False)
        digest = hashlib.sha256(Path("data/manifest.json").read_bytes()).hexdigest()
        emit(out, dict(phase="config", flags=vars(args), data=digest, torch=torch.__version__))
    from .loader import load

    model = load(os.environ["DEEPSEEK_MODEL"], groups[1])
    check_params(model, args.ep)
    trainable = [p for p in model.parameters() if p.requires_grad]
    start = [p.detach().cpu().clone() for p in trainable]
    for length in args.lengths:
        if args.paired:
            from .paired import alternate

            alternate(model, groups, out, length, args, start, update, finish)
            continue
        for mode in args.modes:
            with torch.no_grad():
                for p, src in zip(trainable, start, strict=True):
                    p.copy_(src)
            train_one(model, mode, length, args, groups, out)
    dist.barrier()
    emit(out, dict(phase="done"))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

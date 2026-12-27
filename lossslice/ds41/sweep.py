"""Replay-budget intervention on one fixed checkpoint with the original causal context."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .inputs import batch
from .plan import shard
from .runtime import check_params, report, setup


def positions(data, group):
    t = np.asarray(data.targets)
    part, valid = shard(t, dist.get_world_size(group), dist.get_rank(group))
    part = part[valid]
    start_idx = np.flatnonzero(np.diff(t) > 1) + 1
    starts = t[start_idx]
    if not len(starts):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    idx = np.maximum(np.searchsorted(starts, part, side="right") - 1, 0)
    loc = part - starts[idx]
    mask = (loc >= 0) & (loc < 4)
    gap = (starts - t[start_idx - 1] - 1)[idx]
    return loc[mask], gap[mask]


@torch.no_grad()
def load_adapters(model, path, ep, replica):
    """Restore non-shared disks, replicating a shard only within its EP replica group."""
    rank = dist.get_rank()
    local = None
    step = torch.zeros(1, dtype=torch.long, device="cuda")
    if rank < ep:
        local = torch.load(Path(path) / f"rank{rank:03d}.pt", map_location="cpu", weights_only=True)
        assert ep == local["ep"]
        step.fill_(local["step"])
    dist.broadcast(step, src=0)
    train = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    if local:
        assert local["step"] == step.item()
        expected = {k for k, _ in train if rank == 0 or ".ffn.experts." in k}
        assert set(local["params"]) == expected
    for expert in (False, True):
        parts = [(k, p) for k, p in train if (".ffn.experts." in k) == expert]
        owner = rank % ep if expert else 0
        if rank == owner:
            flat = torch.cat([local["params"][k].flatten() for k, _ in parts]).cuda()
        else:
            flat = torch.empty(
                sum(p.numel() for _, p in parts), device="cuda", dtype=parts[0][1].dtype
            )
        if not expert or replica is not None:
            dist.broadcast(flat, src=owner, group=replica if expert else dist.group.WORLD)
        cursor = 0
        for _, p in parts:
            p.copy_(flat[cursor : cursor + p.numel()].view_as(p))
            cursor += p.numel()
        assert cursor == flat.numel()
        del flat
    return step.item()


@torch.no_grad()
def run_eval(model, cg, args):
    from .forward import run

    for step in range(args.offset, args.offset + args.batches):
        data = batch(args.length, step, cg)
        loc, gap = positions(data, cg)
        refs = {}
        for mode in args.modes:
            loss, log_probs, rows = run(model, cg, data, mode, probe=True)
            assert len(log_probs) == len(loc)
            if not refs:
                assert mode == "full"
                refs["sweep"] = log_probs
            if mode == "exact":
                refs["sweep_exact"] = log_probs
            dist.all_reduce(loss)
            occupancy = torch.tensor(rows, device="cuda", dtype=torch.long)
            dist.all_reduce(occupancy)
            for phase, ref in refs.items():
                kl = (ref.exp() * (ref - log_probs)).sum(-1)
                disagrees = ref.argmax(-1) != log_probs.argmax(-1)
                bins = np.minimum(np.searchsorted([128, 512, 2048, 8192], gap, side="right"), 4)
                group = torch.as_tensor(loc * 5 + bins, device="cuda")
                metrics = torch.stack((torch.ones_like(kl), kl, disagrees.float()), dim=-1)
                sums = torch.zeros((20, 3), dtype=torch.float64, device="cuda")
                sums.index_add_(0, group, metrics.double())
                dist.all_reduce(sums)
                if dist.get_rank() == 0:
                    denom = dist.get_world_size() * args.length * 20
                    count, total, disagree = sums.sum(0).tolist()
                    report(
                        phase=phase,
                        mode=mode,
                        length=args.length,
                        step=step,
                        n=int(count),
                        kl=total / max(1, count),
                        nll=loss.item(),
                        count=data.count,
                        disagree=disagree / max(1, count),
                        bins=sums.tolist(),
                        useful=occupancy[0].item() / denom,
                        physical=occupancy[1].item() / denom,
                    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--cp", type=int, default=8)
    p.add_argument("--ep", type=int, default=64)
    p.add_argument("--load")
    p.add_argument("--gradient-batches", type=int, default=0)
    p.add_argument("--sites", choices=["first", "last"], nargs="+", default=["first"])
    p.add_argument("--positions", type=int, nargs="+", default=[0, 2])
    p.add_argument(
        "--modes",
        nargs="+",
        default=["full", "exact", "b0", "b16", "b32", "b64", "b128", "b256", "b512"],
    )
    args = p.parse_args()
    cg, eg, rg = setup(args.cp, args.ep)
    from .loader import load

    model = load(os.environ["DEEPSEEK_MODEL"], eg).eval()
    check_params(model, args.ep)
    if args.load:
        report(phase="restored", step=load_adapters(model, args.load, args.ep, rg))
    model.requires_grad_(False)
    if args.gradient_batches:
        from .mechanism import paths

        for step in range(args.offset, args.offset + args.gradient_batches):
            paths(model, cg, batch(args.length, step, cg), step, args.positions, args.sites)
    run_eval(model, cg, args)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

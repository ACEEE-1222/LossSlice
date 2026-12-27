"""Separate the cost of truncation at evaluation from the effect of the training recipe."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .inputs import batch, validation_offset
from .runtime import check_params, report, setup
from .sweep import load_adapters, positions


def compare(ref, current, loc, cp):
    """Accumulate per-position sums for token-weighted comparisons."""
    kl = (ref.exp() * (ref - current)).sum(-1)
    fail = (ref.argmax(-1) != current.argmax(-1)).float()
    counts = torch.stack((torch.ones_like(kl), kl, fail), dim=1)
    out = torch.zeros((dist.get_world_size() // cp, 4, 3), device="cuda", dtype=torch.double)
    out[dist.get_rank() // cp].index_add_(0, torch.as_tensor(loc, device="cuda"), counts.double())
    dist.all_reduce(out)
    return out


@torch.no_grad()
def evaluate(model, groups, args):
    from .forward import run

    cg, _, rg = groups
    refs = {}
    steps = None
    for arm in args.arms:
        path = Path("runs") / args.tag / f"{args.length}-{arm}"
        restored = load_adapters(model, path, args.ep, rg)
        if steps is None:
            steps = restored
        assert restored == steps
        report(phase="loaded_arm", mode=arm, step=steps)
        for j in range(args.offset, args.offset + args.batches):
            data = batch(args.length, j, cg)
            loc, _ = positions(data, cg)
            loss, logp, _ = run(model, cg, data, "full", probe=True)
            assert len(logp) == len(loc)
            losses = torch.zeros(
                (dist.get_world_size() // args.cp, 2), device="cuda", dtype=torch.float64
            )
            losses[dist.get_rank() // args.cp, 0] = loss.double() * data.count
            losses[dist.get_rank() // args.cp, 1] = len(data.keep)
            dist.all_reduce(losses)
            assert int(losses[:, 1].sum().item()) == data.count
            dist.all_reduce(loss)
            if arm in ("full", "exact"):
                refs[arm, j] = logp
            totals = {}
            for source in ("full", "exact"):
                if (source, j) in refs:
                    totals[source] = compare(refs[source, j], logp, loc, args.cp)
            if arm == "full":
                alt_loss, altp = loss, logp
            else:
                alt_loss, altp, _ = run(model, cg, data, arm, probe=True)
                dist.all_reduce(alt_loss)
            totals["own"] = compare(logp, altp, loc, args.cp)
            if dist.get_rank() == 0:
                stat = {k: v.sum(0).tolist() for k, v in totals.items()}
                cases = {k: v.sum(1).tolist() for k, v in totals.items()}
                report(
                    phase="cross",
                    mode=arm,
                    step=j,
                    checkpoint=restored,
                    nll=loss.item(),
                    restricted_nll=alt_loss.item(),
                    targets=data.count,
                    by_position=stat,
                    by_case=cases,
                    losses=losses.tolist(),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--cp", type=int, default=16)
    p.add_argument("--ep", type=int, default=32)
    p.add_argument("--offset", type=int, help="First batch (default: last complete batches)")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--arms", nargs="+", default=["full", "exact", "b0", "b128", "b256", "tight"])
    args = p.parse_args()
    assert args.arms[:2] == ["full", "exact"]
    groups = setup(args.cp, args.ep)
    if args.offset is None:
        args.offset = validation_offset(args.length, dist.get_world_size() // args.cp, args.batches)
    from .loader import load

    model = load(os.environ["DEEPSEEK_MODEL"], groups[1]).eval()
    check_params(model, args.ep)
    evaluate(model, groups, args)
    dist.barrier()
    report(phase="done")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

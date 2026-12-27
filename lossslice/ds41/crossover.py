"""Test whether a replay-trained checkpoint tolerates its own or other budgets."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .cross import compare
from .inputs import batch, validation_offset
from .runtime import check_params, report, setup
from .sweep import load_adapters, positions


@torch.no_grad()
def evaluate(model, groups, args):
    from .forward import run

    cg, _, rg = groups
    anchors = {}
    for arm in args.arms:
        root = Path("runs") / args.tag / f"{args.length}-{arm}"
        step = load_adapters(model, root, args.ep, rg)
        if step != 50:
            raise ValueError("unexpected checkpoint")
        report(phase="loaded_arm", mode=arm, step=step)
        for j in range(args.offset, args.offset + args.batches):
            data = batch(args.length, j, cg)
            loc, _ = positions(data, cg)
            # The first reference is this arm's own full history. The second
            # unifies execution and weights for comparison across trained arms.
            for mode in args.modes:
                loss, logp, _ = run(model, cg, data, mode, probe=True)
                assert len(logp) == len(loc)
                dist.all_reduce(loss)
                if mode == "full":
                    own = logp
                    if arm == "exact":
                        anchors[j] = logp
                stats = {
                    "within": compare(own, logp, loc, args.cp),
                    "anchor": compare(anchors[j], logp, loc, args.cp),
                }
                if dist.get_rank() == 0:
                    cases = {k: v.sum(1).tolist() for k, v in stats.items()}
                    report(
                        phase="matrix",
                        train=arm,
                        execution=mode,
                        step=j,
                        nll=loss.item(),
                        targets=data.count,
                        cases=cases,
                    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="native50")
    p.add_argument("--cp", type=int, default=16)
    p.add_argument("--ep", type=int, default=32)
    p.add_argument("--offset", type=int, help="First batch (default: last complete batches)")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--arms", nargs="+", default=["exact", "full", "b0", "b128", "b256"])
    p.add_argument("--modes", nargs="+", default=["full", "b0", "b64", "b128", "b256", "b512"])
    args = p.parse_args()
    assert args.arms[0] == "exact" and args.modes[0] == "full"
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

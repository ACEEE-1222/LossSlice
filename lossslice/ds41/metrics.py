"""Summarize paired wall time, memory and routing by context length and method."""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

MATCH_KEYS = ("length", "dp", "ep", "cp", "batch", "targets", "accumulate")


def check_pairs(reference, current):
    if reference.keys() != current.keys():
        raise ValueError("Full and the compared method need the same measured steps")
    for step, item in current.items():
        for name in MATCH_KEYS:
            if reference[step].get(name) != item.get(name):
                raise ValueError(f"mismatched {name} at step {step}")


def share(value, baseline):
    return value / baseline if baseline else None


def aggregate(path):
    """Yield ratios of total time and extrema of per-step ratios after warmup."""
    by_mode = defaultdict(dict)
    valid = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        phase = item.get("phase")
        if phase == "step" and not item["warm"]:
            key = (item["length"], item["mode"])
            step = item["i"]
            if item["wall"] <= 0:
                raise ValueError("wall time must be positive")
            if step in by_mode[key]:
                raise ValueError("duplicate step")
            by_mode[key][step] = item
        elif phase == "validation":
            valid[item["length"], item["train_mode"]] = item["nll"]
    for length, mode in sorted(by_mode):
        full = by_mode.get((length, "full"), {})
        tight = by_mode.get((length, "tight"), {})
        current = by_mode[length, mode]
        check_pairs(full, current)
        ids = sorted(current)
        cnt = len(ids)

        def total(field, source, ids=ids):
            return sum(source[j][field] for j in ids)

        ratios = [full[j]["wall"] / current[j]["wall"] for j in ids]
        has_tight = bool(tight)
        if has_tight:
            check_pairs(tight, current)
        tight_ratios = [tight[j]["wall"] / current[j]["wall"] for j in ids] if has_tight else []
        min_ix, max_ix = ratios.index(min(ratios)), ratios.index(max(ratios))
        wall = total("wall", current)
        yield dict(
            length=length,
            mode=mode,
            n=cnt,
            ep=full[ids[0]]["ep"],
            cp=full[ids[0]]["cp"],
            seconds=wall / cnt,
            median_s=st.median(current[j]["wall"] for j in ids),
            xfull=total("wall", full) / wall,
            xtight=total("wall", tight) / wall if has_tight else None,
            tight_min=min(tight_ratios, default=None),
            tight_max=max(tight_ratios, default=None),
            tight_med=st.median(tight_ratios) if has_tight else None,
            min_step=ids[min_ix],
            max_step=ids[max_ix],
            min_ratio=min(ratios),
            max_ratio=max(ratios),
            win=sum(x > 1 for x in ratios),
            median_ratio=st.median(ratios),
            tps=length * full[ids[0]]["dp"] * cnt / wall,
            hbm=max(current[j]["hbm"] for j in ids),
            local_fraction=total("reader_rows", current) / total("reader_rows", full),
            busiest=total("busiest", current) / total("busiest", full),
            route=share(total("reader_offnode", current), total("reader_offnode", full)),
            total_route=share(
                total("producer_offnode", current) + total("reader_offnode", current),
                total("producer_offnode", full) + total("reader_offnode", full),
            ),
            val=valid.get((length, mode)),
            targets=total("targets", current),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    for path in args.paths:
        for row in aggregate(path):
            report = {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            print(json.dumps({"run": path.name, **report}))


if __name__ == "__main__":
    main()

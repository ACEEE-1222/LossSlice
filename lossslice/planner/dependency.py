"""Compute the input rows required by every cross-decoder layer."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

RowIds = tuple[int, ...]
Mode = Literal["full", "suffix", "tight_span", "exact", "replay", "flat", "saturated"]


@dataclass(frozen=True)
class ReaderPlan:
    """Entry j lists input rows for reader j, with final output rows last."""

    rows: tuple[RowIds, ...]


def _previous_rows(rows: RowIds, offsets: RowIds, radius: int) -> RowIds:
    if radius == 0:
        return rows

    intervals: list[tuple[int, int]] = []
    for stop in rows:
        segment = bisect_right(offsets, stop) - 1
        start = max(offsets[segment], stop - radius)
        if intervals and start <= intervals[-1][1] + 1:
            intervals[-1] = intervals[-1][0], stop
        else:
            intervals.append((start, stop))
    return tuple(row for start, stop in intervals for row in range(start, stop + 1))


def reader_plan(
    targets: RowIds,
    offsets: RowIds,
    radii: RowIds,
    *,
    mode: Mode = "exact",
    replay_radius: int | None = None,
) -> ReaderPlan:
    """Trace local dependencies separately within each packed sample.

    In suffix mode the requested outputs run from the first target to the
    sample end. Tight span ends at the last prediction of each sample.
    Both use exact closure to include any required local inputs.
    In replay mode, replay_radius B allows at most B extra predecessors per
    target. B=0 keeps only target rows. B=128 admits up to 128 predecessors,
    while sliding_window=128 includes the current row and has radius 127.
    """
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or any(left >= right for left, right in pairwise(offsets))
    ):
        raise ValueError("offsets must strictly increase from zero")
    if tuple(sorted(set(targets))) != targets or any(
        row < 0 or row >= offsets[-1] for row in targets
    ):
        raise ValueError("targets must be ordered, unique prediction rows")
    if any(radius < 0 for radius in radii):
        raise ValueError("reader radii must be nonnegative")
    if mode == "saturated":
        if replay_radius is None:
            raise ValueError("saturated replay requires an explicit budget")
        return saturated(targets, offsets, radii, replay_radius)
    if mode == "flat":
        # With unbounded admission every causal predecessor is admitted, even
        # when the finite-depth dependency cone would terminate sooner.
        bound = offsets[-1] if replay_radius is None else replay_radius
        if bound < 0:
            raise ValueError("negative flat admission radius")
        return ReaderPlan((_previous_rows(targets, offsets, bound),) * (len(radii) + 1))
    if mode == "replay":
        if replay_radius is None or replay_radius < 0:
            raise ValueError("replay requires a nonnegative replay radius")
    elif mode not in ("exact", "full", "suffix", "tight_span") or replay_radius is not None:
        raise ValueError("replay radius is only valid in replay mode")

    admitted = (
        set(_previous_rows(targets, offsets, replay_radius)) if replay_radius is not None else None
    )
    if mode == "full":
        dense = tuple(range(offsets[-1]))
        return ReaderPlan((dense,) * (len(radii) + 1))

    rows = targets
    if mode in ("suffix", "tight_span"):
        suffix = []
        for start, end in pairwise(offsets):
            first = bisect_left(targets, start)
            if first < len(targets) and targets[first] < end:
                stop = end if mode == "suffix" else targets[bisect_left(targets, end) - 1] + 1
                suffix.extend(range(targets[first], stop))
        rows = tuple(suffix)
    reverse_plan = [rows]
    for radius in reversed(radii):
        rows = _previous_rows(rows, offsets, radius)
        if admitted is not None:
            rows = tuple(row for row in rows if row in admitted)
        reverse_plan.append(rows)
    return ReaderPlan(tuple(reversed(reverse_plan)))


def saturated(targets, offsets, radii, budget):
    """Expand only until the entire budget has been reached.

    With radii shared by all queries at each depth, the allowed predecessors
    form nested unions of intervals clipped to sample boundaries. At cumulative
    radius H each interval extends by min(H, budget). As soon as H reaches
    budget, the set already includes every admitted row. Earlier layers cannot
    remove a row (self-edge) or add a row outside the admission set.
    """
    if budget < 0 or any(w < 0 for w in radii):
        raise ValueError("negative radius")
    stop, reach = len(radii), 0
    while stop > 0 and reach < budget:
        stop -= 1
        reach += radii[stop]
    plan = reader_plan(targets, offsets, radii[stop:], mode="replay", replay_radius=budget)
    return ReaderPlan((plan.rows[0],) * stop + plan.rows)

"""Score Prefix × Span execution plans for a verified common GRPO prefix."""

from dataclasses import dataclass
from typing import Literal

from .dependency import ReaderPlan

Arm = Literal["full", "prefix", "span", "combined"]


@dataclass(frozen=True)
class GroupWork:
    """Producer rows and reader queries across all trajectories."""

    producer: int
    reader: int


@dataclass(frozen=True)
class MeasuredCosts:
    producer_row: float
    reader_row: float
    prefix_overhead: float
    span_overhead: float


ARMS: tuple[Arm, ...] = ("full", "prefix", "span", "combined")


def group_work(
    lengths: tuple[int, ...],
    shared_prefix: int,
    plans: tuple[ReaderPlan, ...],
    arm: Arm,
) -> GroupWork:
    """Count work after verifying the group's prefix token and position IDs.

    Prefix reuse covers the producer. Reader work remains independent across
    trajectories. Folding reader rows needs its own parity test.
    """
    if not lengths or len(lengths) != len(plans) or arm not in ARMS:
        raise ValueError("provide a plan for each trajectory and a valid arm")
    if not 0 <= shared_prefix < min(lengths):
        raise ValueError("a common prefix must leave a suffix in each branch")
    depth = len(plans[0].rows) - 1
    if depth < 0 or any(len(plan.rows) != depth + 1 for plan in plans):
        raise ValueError("reader depths must match")

    producer = sum(lengths)
    if arm in ("prefix", "combined"):
        producer -= shared_prefix * (len(lengths) - 1)
    reader = sum(lengths) * depth
    if arm in ("span", "combined"):
        reader = sum(len(rows) for plan in plans for rows in plan.rows[1:])
    return GroupWork(producer, reader)


def choose_arm(work: dict[Arm, GroupWork], costs: MeasuredCosts) -> Arm:
    """Use coefficients measured on matching shapes and runtime."""

    def time(arm: Arm) -> float:
        counts = work[arm]
        return (
            counts.producer * costs.producer_row
            + counts.reader * costs.reader_row
            + costs.prefix_overhead * (arm in ("prefix", "combined"))
            + costs.span_overhead * (arm in ("span", "combined"))
        )

    return min(ARMS, key=time)

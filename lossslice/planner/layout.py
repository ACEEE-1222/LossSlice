"""Assign ordered reader rows to context-parallel ranks."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import pairwise

from .dependency import RowIds


@dataclass(frozen=True)
class Layout:
    parts: tuple[RowIds, ...]

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(map(len, self.parts))

    def padded_positions(self) -> RowIds:
        width = max(self.counts)
        return tuple(row for part in self.parts for row in part + (-1,) * (width - len(part)))


def _validate_rows(rows: RowIds, world_size: int) -> None:
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if any(left >= right for left, right in pairwise(rows)) or any(row < 0 for row in rows):
        raise ValueError("rows must be nonnegative and strictly increasing")


def balanced(rows: RowIds, world_size: int) -> Layout:
    """Preserve row order and keep rank sizes within one row."""
    _validate_rows(rows, world_size)
    width, remainder = divmod(len(rows), world_size)
    parts = []
    offset = 0
    for rank in range(world_size):
        stop = offset + width + (rank < remainder)
        parts.append(rows[offset:stop])
        offset = stop
    return Layout(tuple(parts))


def by_owner(rows: RowIds, local_length: int, world_size: int) -> Layout:
    """Keep each row on the rank owning its original contiguous token block."""
    _validate_rows(rows, world_size)
    if local_length < 1 or (rows and rows[-1] >= local_length * world_size):
        raise ValueError("rows must fit in the positive-length rank blocks")
    cuts = [bisect_left(rows, rank * local_length) for rank in range(world_size + 1)]
    return Layout(tuple(rows[start:end] for start, end in pairwise(cuts)))

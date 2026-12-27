"""Paired speedups and baselines for the native training log."""

import json

import pytest

from .metrics import aggregate


def step(i, mode, wall):
    return dict(
        phase="step",
        length=32768,
        cp=16,
        ep=32,
        dp=4,
        i=i,
        mode=mode,
        batch=i % 2,
        warm=i == 0,
        wall=wall,
        targets=100,
        hbm=64 + i,
        reader_rows=256 if mode == "full" else 64,
        busiest=16,
        producer_offnode=0,
        reader_offnode=0,
    )


def summarize(tmp_path, rows):
    p = tmp_path / "timing.jsonl"
    p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {row["mode"]: row for row in aggregate(p)}


def test_wall_ratio_of_sums(tmp_path):
    rows = []
    for arm, times in {
        "full": [1, 3, 7, 9, 5],
        "tight": [1, 2, 6, 8, 4],
        "b128": [10, 5, 3, 4, 2],
    }.items():
        rows.extend(step(i, arm, cost) for i, cost in enumerate(times))
    rows.append(dict(phase="validation", length=32768, train_mode="b128", nll=1.23))
    totals = summarize(tmp_path, rows)
    result = totals["b128"]
    assert result["n"] == 4 and result["win"] == 3
    assert result["xfull"] == pytest.approx(24 / 14)
    assert result["xtight"] == pytest.approx(20 / 14)
    assert (result["min_step"], result["max_step"]) == (1, 4)
    assert (result["min_ratio"], result["max_ratio"]) == (3 / 5, 5 / 2)
    assert result["local_fraction"] == 0.25 and result["hbm"] == 68
    assert result["val"] == 1.23
    assert result["route"] is None and result["total_route"] is None
    assert totals["full"]["xfull"] == 1


def test_topology_and_optional_tight_span(tmp_path):
    full = step(3, "full", 2.0)
    sparse = step(3, "exact", 1.5)
    full.update(producer_offnode=10, reader_offnode=20)
    sparse.update(producer_offnode=10, reader_offnode=5)
    result = summarize(tmp_path, [sparse, full])["exact"]
    assert result["route"] == 0.25 and result["total_route"] == 0.5
    assert result["xtight"] is None


@pytest.mark.parametrize("field", ["cp", "ep", "batch", "targets", "dp", "accumulate"])
def test_only_like_batches_are_compared(tmp_path, field):
    changed = step(1, "b128", 1)
    changed[field] = 77
    with pytest.raises(ValueError, match=field):
        summarize(tmp_path, [step(1, "full", 1), changed])


def test_unpaired_or_duplicate_step(tmp_path):
    a, b = step(1, "full", 3), step(1, "exact", 2)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(tmp_path, [a, b, b])
    with pytest.raises(ValueError, match="same measured steps"):
        summarize(tmp_path, [a, b, step(2, "full", 4)])

"""Packed dependency, CP layout, and grouped scheduling contracts."""

import pytest

from lossslice.config import load_config
from lossslice.planner.dependency import reader_plan
from lossslice.planner.layout import balanced, by_owner
from lossslice.planner.schedule_2d import (
    ARMS,
    MeasuredCosts,
    choose_arm,
    group_work,
)


def test_zero_writeback_keeps_only_prediction_rows():
    plan = reader_plan((0, 5, 7), (0, 3, 8), (0, 0, 0))
    assert plan.rows == ((0, 5, 7),) * 4


def test_exact_closure_traces_radii_in_order_and_stops_at_sample_boundary():
    plan = reader_plan((5, 10), (0, 6, 12), (2, 1))
    assert plan.rows == ((2, 3, 4, 5, 7, 8, 9, 10), (4, 5, 9, 10), (5, 10))
    plan = reader_plan((6,), (0, 6, 12), (127, 127))
    assert plan.rows == ((6,),) * 3


def test_replay_halo_does_not_expand_per_layer():
    kwargs = {"mode": "replay", "replay_radius": 128}
    plan = reader_plan((299,), (0, 300), (127,) * 3, **kwargs)
    assert tuple(rows[0] for rows in plan.rows) == (171, 171, 172, 299)
    assert plan.rows[0] == tuple(range(171, 300))


def test_no_supervision_is_supported():
    assert reader_plan((), (0, 4), (127,) * 2).rows == ((), (), ())


@pytest.mark.parametrize(
    "targets, offsets, radii",
    [((1, 1), (0, 4), (0,)), ((4,), (0, 4), (0,)), ((1,), (0, 2, 2), (0,)), ((1,), (0, 4), (-1,))],
)
def test_invalid_geometry(targets, offsets, radii):
    with pytest.raises(ValueError):
        reader_plan(targets, offsets, radii)


def test_balanced_layout_preserves_order_and_pads_empty_ranks():
    rows = (1, 7, 8, 9, 12, 19, 23)
    assert balanced(rows, 1).parts == (rows,)
    layout = balanced(rows, 3)
    assert layout.parts == ((1, 7, 8), (9, 12), (19, 23))
    assert layout.counts == (3, 2, 2)
    assert layout.padded_positions() == (1, 7, 8, 9, 12, -1, 19, 23, -1)
    assert balanced((2,), 3).padded_positions() == (2, -1, -1)
    assert balanced((), 2).padded_positions() == ()


def test_prefix_and_span_account_for_disjoint_work():
    lengths = (10, 13)
    plans = (reader_plan((9,), (0, 10), (0, 0)), reader_plan((9, 12), (0, 13), (0, 0)))
    work = {arm: group_work(lengths, 7, plans, arm) for arm in ARMS}
    assert [(x.producer, x.reader) for x in work.values()] == [(23, 46), (16, 46), (23, 6), (16, 6)]
    assert choose_arm(work, MeasuredCosts(1, 1, 1, 1)) == "combined"
    assert choose_arm(work, MeasuredCosts(1, 1, 8, 1)) == "span"
    assert choose_arm(work, MeasuredCosts(1, 1, 8, 50)) == "full"


def test_suffix_closes_local_edges_and_skips_unsupervised_segments():
    offsets = (0, 6, 9, 15, 17)
    targets = (2, 4, 13)
    plan = reader_plan(targets, offsets, (2, 1), mode="suffix")
    assert plan.rows == (
        (*range(6), *range(10, 15)),
        (*range(1, 6), *range(12, 15)),
        (2, 3, 4, 5, 13, 14),
    )
    assert reader_plan((), offsets, (2,), mode="suffix").rows == ((), ())


def test_replay_zero_keeps_only_supervised_rows_at_every_layer():
    targets = (1, 2, 13)
    plan = reader_plan(targets, (0, 7, 17), (127,) * 3, mode="replay", replay_radius=0)
    assert plan.rows == (targets,) * 4


def test_by_owner_preserves_original_shards_and_includes_empty_ranks():
    layout = by_owner((0, 3, 7, 8), local_length=3, world_size=4)
    assert layout.parts == ((0,), (3,), (7, 8), ())
    assert layout.padded_positions() == (0, -1, 3, -1, 7, 8, -1, -1)
    assert by_owner((), 3, 2).parts == ((), ())
    with pytest.raises(ValueError):
        by_owner((12,), 3, 4)


def test_reference_config_packaged_and_overridable(tmp_path):
    from importlib.resources import files

    source = files("lossslice").joinpath("configs", "reference.yaml")
    cfg = load_config()
    assert cfg.models.hysparse2.reader_sources == [0, 0, 1]
    assert cfg.models.hysparse2.writeback_radius == 0
    assert cfg.models.deepseek_v41.global_sources == 1
    assert cfg.models.deepseek_v41.replay_radii == [128, 256]
    assert cfg.models.deepseek_v41.sliding_window == 128
    assert cfg.planner.context_ranks == [1, 4, 8]
    assert cfg.planner.group_sizes == [4, 8, 16]
    assert tuple(cfg.planner.arms) == ARMS
    path = tmp_path / "custom.yaml"
    path.write_text(source.read_text().replace("sliding_window: 128", "sliding_window: 8"))
    radius = load_config(path).models.deepseek_v41.sliding_window - 1
    assert reader_plan((15,), (0, 16), (radius,)).rows[0] == tuple(range(8, 16))

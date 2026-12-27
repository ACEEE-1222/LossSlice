import pytest
import torch

from lossslice.models.depth import set_passes
from lossslice.planner.dependency import reader_plan
from lossslice.scripts.depth_gate import check, tiny


@pytest.mark.parametrize(
    "family,producer,reader",
    [("gemma4", 1, 3), ("gemma4", 2, 1), ("deepseek_v41", 1, 2), ("hysparse2", 3, 1)],
)
def test_repeated_gradients_match_unchecked_full(family, producer, reader):
    torch.set_num_threads(2)
    item = check(family, producer, reader)
    assert item["comparisons"]["exact"]["missing_gradients"] == 0


def test_cone_repeats_keep_the_same_physical_weights():
    adapter = tiny("deepseek_v41")
    original = list(map(id, adapter.parameters()))
    for k in (2, 3, 1):
        set_passes(adapter, reader=k)
        assert (127,) * (4 * k) == adapter.radii
        assert original == list(map(id, adapter.parameters()))
        counts = reader_plan((2500,), (0, 2501), adapter.radii)
        assert len(counts.rows[0]) == 127 * 4 * k + 1
        limit = reader_plan((2500,), (0, 2501), adapter.radii, mode="replay", replay_radius=128)
        assert len(limit.rows[0]) == 129


def test_flat_masks_on_disjoint_documents():
    data = (4, 8, 12), (0, 6, 14), (3, 3)
    plan = reader_plan(*data, mode="flat", replay_radius=1)
    assert plan.rows == ((3, 4, 7, 8, 11, 12),) * 3
    assert reader_plan(*data, mode="flat").rows[0] == (*range(5), *range(6, 13))
    with pytest.raises(ValueError):
        reader_plan(*data, mode="flat", replay_radius=-1)

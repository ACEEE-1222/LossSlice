from lossslice.scripts.qwen_paired import cases
from lossslice.trainers.paired_replay import REPLAY, TIMING, layer_rows
from lossslice.trainers.runtime import Packed


def test_matrix_includes_all_paired_baselines():
    assert len(REPLAY) == 8
    assert set(cases("pareto")["local-p1r1"]) == set(TIMING)
    grid = cases("depth")
    assert len(grid) == 8
    for k in range(1, 4):
        assert "B128" in grid[f"local-p1r{k}"]
        assert "TightSpan" in grid[f"ro-p{k}r1"]


def test_layer_counts_and_imbalance():
    batch = Packed.build([dict(input_ids=[1] * 5000, labels=[-100] * 4994 + [1] * 6)], "cpu")
    rows = {k: layer_rows(batch, (127,) * 24, s) for k, s in TIMING.items()}
    assert rows["Exact"]["entry_rows"] == 24 * 127 + 6
    assert rows["B128"]["entry_rows"] == 134
    assert rows["B128"]["layer_rows"][-1] == 6
    assert rows["Flat128"]["layer_rows"] == [134] * 24
    assert rows["FlatInf"]["layer_rows"] == [4999] * 24
    assert rows["Exact"]["cp_by_owner"][-1] > rows["Exact"]["cp_executed"][-1]

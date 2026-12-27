"""Per-document ranges and matched tail controls for dense Gemma readers."""

from ..planner.dependency import reader_plan


def test_tight_span_skips_empty_and_trims_per_sample():
    offsets = (0, 8, 13, 20, 29)
    targets = (1, 4, 16, 21, 25)
    span = reader_plan(targets, offsets, (0, 0), mode="tight_span")
    assert span.rows == ((1, 2, 3, 4, 16, 21, 22, 23, 24, 25),) * 3
    assert reader_plan((), offsets, (0,), mode="tight_span").rows == ((), ())


def test_tight_span_closure_stops_at_document_boundary():
    plan = reader_plan((3, 5, 7), (0, 5, 10), (2,), mode="tight_span")
    assert plan.rows == ((1, 2, 3, 5, 6, 7), (3, 5, 6, 7))


def test_tail_preserves_target_counts_and_shift():
    from ..scripts.gemma_strong_baseline import tail
    from ..trainers.runtime import Packed

    rows = [
        {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, -100, 4, -100]},
        {"input_ids": [1, 2, 3], "labels": [-100] * 3},
    ]
    batch = Packed.build(list(map(tail, rows)), "cpu")
    assert batch.targets == (2, 3)
    assert batch.gold.tolist() == [4, 5]
    assert batch.offsets == (0, 5, 8)
    assert rows[0]["labels"][1] == 2
    span = reader_plan(batch.targets, batch.offsets, (0,), mode="tight_span")
    assert span.rows[0] == batch.targets

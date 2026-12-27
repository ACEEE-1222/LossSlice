import torch

from lossslice.eval.offsets import offsets, reduce_logits, summary, take
from lossslice.trainers.runtime import Packed, Parallel


def test_no_prompt_or_parser_feedback_counted():
    row = dict(
        input_ids=[1, 3, 151665, 7, 151666, 2, 4, 9, 10, 2],
        labels=[-100, 3, -100, -100, -100, 2, 4, -100, -100, 2],
    )
    assert offsets(row) == {5: 1, 6: 2}
    batch = Packed.build([row, row], "cpu")
    index, gold, delta = take(batch, Parallel())
    assert index.tolist() == [1, 2, 5, 6]
    assert gold.tolist() == [2, 4, 2, 4]
    assert delta.tolist() == [1, 2, 1, 2]
    assert not offsets(row, "gemma")
    row["input_ids"][2:5] = [50, 2, 51]
    assert offsets(row, "gemma") == {5: 1, 6: 2}


def test_absolute_offsets_and_orientation():
    torch.manual_seed(20261205)
    ref = torch.randn(73, 15, dtype=torch.float64)
    cand = torch.randn_like(ref)
    gold = torch.arange(73) % 15
    total = reduce_logits(ref, cand, gold, torch.arange(1, 74), size=5)
    assert total[:, 0].tolist() == [1, 1, 1, 1, 4, 8, 16, 32, 9]
    results = summary(total)
    kl = (ref.softmax(-1) * (ref.log_softmax(-1) - cand.log_softmax(-1))).sum(-1).mean()
    assert abs(results["all"]["kl_vs_exact"] - kl.item()) < 1e-10
    assert results["first_four"]["flips"] == (ref[:4].argmax(1) != cand[:4].argmax(1)).sum()
    same = summary(reduce_logits(ref, ref, gold, torch.arange(1, 74)))
    assert same["all"]["kl_vs_exact"] == 0


def test_xml_observation_includes_merged_colon_and_line_break():
    from lossslice.eval.offsets import observation

    assert observation([198, 151644, 872, 198, 46, 7347, 59329, 3495, 510], "qwen")
    assert observation([198, 151644, 872, 198, 7771, 3210, 10_613, 7790, 323], "qwen")
    assert not observation([198, 151644, 872, 198, 7771, 6], "qwen")


def test_gemma_supervised_tool_result_opener_and_masked_opener():
    ids = [1, 48, 3, 49, 50, 531, 51, 48, 789, 49, 50, 7, 51, 5, 6]
    for include_opener in (False, True):
        labels = ids.copy()
        for i in (0, 5, 6, 11, 12):
            labels[i] = -100
        if not include_opener:
            labels[4] = labels[10] = -100
        row = {"input_ids": ids, "labels": labels}
        found = offsets(row, "gemma")
        assert found[7] == found[13] == 1
        assert found[8] == found[14] == 2
        assert 5 not in found and 6 not in found
        batch = Packed.build([row, row], "cpu")
        indices, gold, delta = take(batch, Parallel(), "gemma", 1)
        assert [batch.targets[i] for i in indices.tolist()] == [6, 12, 21, 27]
        assert gold.tolist() == [48, 5] * 2
        assert delta.tolist() == [1] * 4


def test_gemma_unrelated_close_is_not_a_tool_handoff():
    row = dict(input_ids=[1, 3, 50, 532, 51, 48, 72], labels=[-100, 3, 50, -100, -100, 48, 72])
    assert not offsets(row, "gemma")

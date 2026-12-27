import pytest
import torch

from lossslice.eval.influence import Influence, one_query
from lossslice.scripts.qwen_influence import gate


def test_unmodified_gradient_and_split_paths():
    result = gate()
    assert result["missing_gradients"] == 0 and result["max_reader_outside_cone"] == 0


def test_single_gqa_query_has_correct_head_mapping():
    torch.manual_seed(44)
    q = torch.randn(1, 6, 8)
    k = torch.randn(8, 2, 8)
    p = one_query(q, k, 0.25)
    for h in range(6):
        torch.testing.assert_close(p[:, h], (0.25 * k[:, h // 3] @ q[0, h]).softmax(0))
    with pytest.raises(ValueError):
        Influence(0, 127)

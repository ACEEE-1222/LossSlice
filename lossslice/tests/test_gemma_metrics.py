import json

import pytest

from lossslice.scripts.run_gemma_sft import _parity
from lossslice.trainers.gemma_metrics import PHASES, span_sizes, work_metrics
from lossslice.trainers.runtime import Packed


def test_dp_work_keeps_internal_gaps_out_of_document_boundaries():
    row = {"input_ids": [1, 2, 3, 4, 5, 6], "labels": [-100, 2, -100, -100, 5, -100]}
    batch = Packed.build([row, row], "cpu")
    assert span_sizes(batch) == (12, 12, 8, 4)
    record = dict(global_tokens=12, global_target_tokens=4, active_rows=8)
    record.update({"t_" + k + "_s": 0.1 for k in PHASES})
    result = work_metrics(record, batch)
    assert result["internal_gap_rows"] == 4
    assert result["global_active_rows"] == result["slowest_rank_active_rows"] == 8
    assert result["max_rank_active_fraction"] == 8 / 12
    assert result["max_dp_producer_bwd_s"] == 0.1


def test_native_gate_requires_tight_span_and_all_parameters(tmp_path):
    proof = {
        "gradient_comparisons": {
            arm: dict(
                tensors_checked=623,
                max_abs_loss_diff=0,
                missing_gradients=[],
                rel_l2_grad_diff=0.00001,
            )
            for arm in ("suffix", "tight_span", "exact")
        }
    }
    path = tmp_path / "proof.json"
    path.write_text(json.dumps(proof))
    assert _parity(path)["passed"]
    proof["gradient_comparisons"]["tight_span"]["tensors_checked"] -= 1
    path.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="tight_span"):
        _parity(path)

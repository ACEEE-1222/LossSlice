import pytest
import torch

from lossslice.models.gemma_writeback import window
from lossslice.ops.masks import _run_attention, sparse_attention
from lossslice.scripts.gemma_writeback_gate import audit, tiny


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_controlled_gradients(alpha):
    torch.set_num_threads(2)
    results = audit(alpha, 3)
    assert results["aperture"] == 45
    assert results["gradient_comparisons"]["exact"]["missing_gradients"] == 0


def test_projection_is_copied_not_tied():
    model = tiny(1.0)
    assert model.anchor_id == 4
    anchor = model.core.layers[4].self_attn
    for i, r in enumerate(model.radii):
        if (i + 1) % 6:
            assert r == 127
            layer = model.core.layers[model.boundary + i].native.self_attn
            for name in ("k_proj", "v_proj", "k_norm"):
                x, y = getattr(layer, name).weight, getattr(anchor, name).weight
                assert x is not y and torch.equal(x, y)
        else:
            assert r == 0 and model.core.layers[model.boundary + i].self_attn.is_kv_shared_layer


def test_absolute_window_including_short_holes_and_document_ends():
    torch.manual_seed(2)
    for radius in (1, 4, 7, 127):
        before = (0, 1, 3, 5, 6, 7, 9, 10, 11, 13, 16, 17, 18, 19)
        after = (0, 3, 5, 6, 7, 10, 11, 16, 18, 19)
        seg = torch.arange(21) // 10
        plan = window(before, after, (0, 10, 20), radius)
        q = torch.randn(1, 4, len(after), 8)
        k, v = torch.randn(2, 1, 2, len(before), 8)
        ref = sparse_attention(
            q, k, v, torch.tensor(after), torch.tensor(before), seg, radius, scale=1.0
        )
        out = _run_attention(q, k, v, plan.local, radius, 1.0)
        torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)


def test_export_preserves_other_weights():
    from lossslice.trainers.writeback_eval import split_weights

    weights = tiny(0.5).state_dict()
    base, branch = split_weights(weights)
    assert len(branch) == 45 and len(branch) + len(base) == len(weights)
    assert not set(base).intersection(branch)
    for k, v in weights.items():
        key = k.replace(".native.", ".")
        if key in base:
            assert torch.equal(base[key], v)
        else:
            assert torch.equal(branch[key], v.bfloat16())


def test_proof_rejects_missing_mode_and_failed_gradient(tmp_path):
    import json

    from lossslice.trainers.writeback_eval import check_gate

    gate = tmp_path / "gate.json"
    results = audit(1.0, 127)
    gate.write_text(json.dumps([results]))
    assert check_gate(gate, 1.0)["aperture"] == 1905
    with pytest.raises(ValueError):
        check_gate(gate, 0.5)
    results["gradient_comparisons"]["B32"]["missing_gradients"] = 1
    gate.write_text(json.dumps([results]))
    with pytest.raises(ValueError):
        check_gate(gate, 1.0)

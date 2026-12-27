"""Native Gemma parity, rematerialization and attention backends."""

import pytest
import torch
from transformers import Gemma4TextConfig, Gemma4TextModel

from lossslice.models.gemma4 import Gemma4Adapter


@pytest.mark.parametrize("offload_inputs", [False, True])
def test_official_tiny_gemma_native_vs_sliced(offload_inputs):
    torch.manual_seed(94)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        vocab_size_per_layer_input=64,
        hidden_size=32,
        hidden_size_per_layer_input=8,
        intermediate_size=48,
        num_hidden_layers=4,
        num_kv_shared_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        layer_types=["sliding_attention", "full_attention"] * 2,
        sliding_window=5,
    )
    cfg._attn_implementation = "sdpa"
    core = Gemma4TextModel(cfg).float().eval()
    ids = torch.randint(0, 64, (29,))
    expected = torch.cat(
        [
            core(ids[None, :13], use_cache=False).last_hidden_state[0, [2, 9]],
            core(ids[None, 13:], use_cache=False).last_hidden_state[0, [1, 14]],
        ]
    )
    adapter = Gemma4Adapter(core)
    sliced = adapter(ids, (0, 13, 29), (2, 9, 14, 27))
    torch.testing.assert_close(sliced, expected, atol=8e-6, rtol=0)
    params = tuple(core.parameters())
    dense_grads = torch.autograd.grad(sliced.sum(), params, allow_unused=True)
    adapter.activation_checkpointing = True
    adapter.offload_checkpoint_inputs = offload_inputs
    remat = adapter(ids, (0, 13, 29), (2, 9, 14, 27))
    replay_grads = torch.autograd.grad(remat.sum(), params, allow_unused=True)
    for dense, replay in zip(dense_grads, replay_grads, strict=True):
        torch.testing.assert_close(dense, replay, atol=1e-6, rtol=0)


def test_long_gemma_uses_block_backend(tmp_path, monkeypatch):
    from transformers import Gemma4TextConfig, Gemma4TextModel

    from lossslice.models import gemma4

    cfg = Gemma4TextConfig(
        vocab_size=32,
        vocab_size_per_layer_input=32,
        hidden_size=16,
        hidden_size_per_layer_input=4,
        intermediate_size=24,
        num_hidden_layers=4,
        num_kv_shared_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        layer_types=["sliding_attention", "full_attention"] * 2,
        sliding_window=16,
    )
    cfg._attn_implementation = "sdpa"
    net = gemma4.Gemma4Adapter(Gemma4TextModel(cfg).float().eval())
    ids = torch.arange(2050) % 32

    def no_dense(*args):
        raise AssertionError("dense model-level mask allocated")

    monkeypatch.setattr(gemma4, "visible", no_dense)
    out = net(ids, (0, 1024, 2050), (45, 1003, 1390, 2040))
    out.square().mean().backward()
    assert out.shape == (4, 16) and torch.isfinite(net.core.embed_tokens.weight.grad).all()


def test_dense_gemma_global_attention_obeys_chunk_budget(monkeypatch):
    from transformers.integrations import sdpa_attention

    from lossslice.models.gemma_attention import GlobalChunks, packed_attention

    module = torch.nn.Module()
    module.num_key_value_groups = 2
    inputs = tuple(torch.randn(1, heads, 31, 8, requires_grad=True) for heads in (2, 1, 1))
    rows, offsets = tuple(range(31)), (0, 17, 31)
    oracle, _ = packed_attention(module, *inputs, GlobalChunks(rows, offsets), scaling=0.35)
    oracle_grad = torch.autograd.grad(oracle.square().sum(), inputs)
    sdpa = sdpa_attention.sdpa_attention_forward
    budget = 68
    calls = []

    def bounded(module, q, k, v, mask, **kwargs):
        assert mask is not None and q.size(2) * k.size(2) <= budget
        calls.append((q.size(2), k.size(2)))
        return sdpa(module, q, k, v, mask, **kwargs)

    monkeypatch.setattr(sdpa_attention, "sdpa_attention_forward", bounded)
    output, _ = packed_attention(module, *inputs, GlobalChunks(rows, offsets, budget), scaling=0.35)
    grads = torch.autograd.grad(output.square().sum(), inputs)
    assert len(calls) > 2
    torch.testing.assert_close(output, oracle, rtol=1e-5, atol=2e-6)
    for grad, expected in zip(grads, oracle_grad, strict=True):
        torch.testing.assert_close(grad, expected, rtol=1e-5, atol=4e-6)

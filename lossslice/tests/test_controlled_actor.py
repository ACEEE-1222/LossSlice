"""CPU checks of mixed readout, ragged paged cache offsets, and learned tensors."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lossslice.integrations.writeback_serving import (
    LAYERS,
    PROJECTIONS,
    Blend,
    clipped_metadata,
    restore_sidecar,
)


class TritonAttnBackend:
    def __init__(self):
        self.forward_metadata = SimpleNamespace(
            window_kv_indptr=torch.tensor([0, 3, 131, 642], dtype=torch.int32),
            window_kv_indices=torch.randperm(642),
            window_kv_offsets=torch.tensor([0, 0, 456], dtype=torch.int32),
        )


def test_packed_short_exact_and_long_decode_windows():
    meta = TritonAttnBackend().forward_metadata
    compact = clipped_metadata(meta)
    assert compact.window_kv_indptr.tolist() == [0, 3, 131, 259]
    assert compact.window_kv_indptr.dtype == torch.int32
    assert compact.window_kv_offsets.tolist() == [0, 0, 839]
    prev = meta.window_kv_indices
    torch.testing.assert_close(compact.window_kv_indices, torch.cat((prev[:131], prev[-128:])))
    assert meta.window_kv_indptr.tolist() == [0, 3, 131, 642]
    assert meta.window_kv_offsets.tolist() == [0, 0, 456]


class MockAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_id = 22
        self.sliding_window_size = 511

    def forward(self, q, k, v, batch, save_kv_cache):
        local = self.layer_id != 22
        assert save_kv_cache == local
        resource = batch.backend.forward_metadata.window_kv_indices
        assert len(resource) == (259 if local else 642)
        if local:
            assert self.sliding_window_size == 127
            return q * k + v
        assert k is None and v is None
        assert self.sliding_window_size == 511
        return q**2


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_writeback_and_shared_norms_before_projection(alpha):
    torch.manual_seed(6)
    backend = TritonAttnBackend()
    meta = backend.forward_metadata
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True), backend=backend)
    bank = MockAttention()
    op = Blend(bank, 24, alpha)
    args = [torch.randn(6, 5, requires_grad=True) for _ in range(3)]
    real = op.compute(backend, *args, batch)
    q, k, v = args
    ref = q * k + v if alpha == 1 else (q * k + v + q**2) / (2**0.5)
    torch.testing.assert_close(real, ref)
    torch.testing.assert_close(
        torch.autograd.grad(real.sum(), args), torch.autograd.grad(ref.sum(), args)
    )
    assert backend.forward_metadata is meta
    assert bank.layer_id == 22
    with pytest.raises(RuntimeError):
        op.compute(backend, q, None, v, batch)


def test_overlay_is_exactly_45_tensors_preserving_q():
    layers = {}
    state = {}
    for i in LAYERS:
        attn = SimpleNamespace(
            qkv_proj=nn.Linear(4, 10, bias=False),
            k_norm=nn.LayerNorm(2),
            q_size=6,
            kv_size=2,
            attn=MockAttention(),
            is_kv_shared_layer=True,
            kv_shared_layer_index=22,
        )
        layers[i] = SimpleNamespace(self_attn=attn)
        for j, name in enumerate(PROJECTIONS):
            state[f"adapter.core.layers.{i}.self_attn." + name] = torch.full(
                (2,) if j == 2 else (2, 4), float(i + j)
            )
    q = {i: layers[i].self_attn.qkv_proj.weight[:6].clone() for i in LAYERS}
    keys = restore_sidecar(layers, state, 0.5)
    assert len(keys) == 45
    for i in LAYERS:
        m = layers[i].self_attn
        torch.testing.assert_close(m.qkv_proj.weight[:6], q[i])
        assert (m.qkv_proj.weight[6:8] == i).all()
        assert (m.qkv_proj.weight[8:] == i + 1).all()
        assert (m.k_norm.weight == i + 2).all()
        assert not m.is_kv_shared_layer
        assert m.attn.local.layer_id == i

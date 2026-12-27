"""CPU FP32 gates on native HF layers, with two controlled Shared-KV architectures."""

import pytest
import torch
from transformers import (
    Glm4MoeConfig,
    Glm4MoeForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

from lossslice.models.glm4_moe import Glm4MoeAdapter, pack_experts, unpack_experts
from lossslice.models.qwen3 import Qwen3Adapter


def tiny(kind, family):
    common = dict(
        vocab_size=71,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=4,
        head_dim=8,
        tie_word_embeddings=False,
    )
    moe = dict(moe_intermediate_size=24, num_experts_per_tok=2)
    if kind == "dense":
        cfg, cls, adapter = Qwen3Config(**common), Qwen3ForCausalLM, Qwen3Adapter
    elif kind == "moe":
        cfg = Qwen3MoeConfig(**common, **moe, num_experts=4)
        cls, adapter = Qwen3MoeForCausalLM, Qwen3Adapter
    else:
        cfg = Glm4MoeConfig(
            **common,
            **moe,
            n_routed_experts=4,
            n_shared_experts=1,
            first_k_dense_replace=1,
            n_group=1,
            topk_group=1,
            use_qk_norm=True,
            partial_rotary_factor=0.5,
        )
        cls, adapter = Glm4MoeForCausalLM, Glm4MoeAdapter
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "eager"
    return adapter(cls(cfg), family).float().eval()


@pytest.mark.parametrize("kind", ["dense", "moe", "glm"])
@pytest.mark.parametrize("family", ["hysparse2", "deepseek_v41"])
def test_all_three_modes_outputs_and_all_named_gradients(kind, family):
    torch.manual_seed(2505)
    model = tiny(kind, family)
    ids = torch.randint(0, 71, (166,))
    offsets, targets = (0, 12, 18, 166), (3, 8, 151, 162)
    weights = torch.randn(len(targets), 71) / 10
    oracle = gradients = None
    max_output = max_gradient = 0.0
    for mode in ("full", "suffix", "exact"):
        model.zero_grad(set_to_none=True)
        logits = model(ids, offsets, targets, mode=mode)
        (logits * weights).sum().backward()
        if oracle is None:
            oracle = logits.detach()
            gradients = {
                n: p.grad.clone() if p.grad is not None else None
                for n, p in model.named_parameters()
            }
            assert gradients["model.lm_head.weight"].abs().max() > 0
            if kind != "dense":
                assert any(
                    "experts.gate_up_proj" in n and g.abs().max() > 0
                    for n, g in gradients.items()
                    if g is not None
                )
        else:
            max_output = max(max_output, (logits.detach() - oracle).abs().max().item())
            torch.testing.assert_close(logits, oracle, atol=9e-6, rtol=0)
            for name, p in model.named_parameters():
                assert (p.grad is None) == (gradients[name] is None), name
                if p.grad is not None:
                    max_gradient = max(max_gradient, (p.grad - gradients[name]).abs().max().item())
                    torch.testing.assert_close(
                        p.grad,
                        gradients[name],
                        atol=9e-6,
                        rtol=0,
                        msg=lambda s, name=name: f"{name}: {s}",
                    )

    print(f"parity {kind} {family} output={max_output:.9g} gradient={max_gradient:.9g}")


@pytest.mark.parametrize("kind", ["dense", "moe", "glm"])
def test_replay_preserves_global_history_and_caps_each_local_layer(kind, monkeypatch):
    from lossslice.models import qwen3

    torch.manual_seed(52)
    model = tiny(kind, "deepseek_v41")
    assert model.sources == (1, 1) and model.radii == (127, 127)
    ids = torch.randint(0, 71, (281,))
    original = qwen3.sparse_attention
    with torch.no_grad():
        exact = model(ids, (0, 281), (280,))
        for budget in (0, 128, 254):
            replay = model(ids, (0, 281), (280,), mode="replay", replay_radius=budget)

            def dense_oracle(q, k, v, qrows, krows, segments, radius=None, halo=budget, **kw):
                if radius is not None:
                    # Keep keys inside the fixed halo for all dense queries.
                    use = krows >= 280 - halo
                    k, v, krows = k[:, :, use], v[:, :, use], krows[use]
                return original(q, k, v, qrows, krows, segments, radius, **kw)

            with monkeypatch.context() as patch:
                patch.setattr(qwen3, "sparse_attention", dense_oracle)
                expected = model(ids, (0, 281), (280,), mode="full")
            torch.testing.assert_close(replay, expected, atol=2e-6, rtol=0)
            if budget < 254:
                assert (replay - exact).abs().max() > 1e-8
            else:
                torch.testing.assert_close(replay, exact, atol=2e-6, rtol=0)


def test_glm_expert_mapping_preserves_each_tensor_and_marks_mtp():
    prefix = "model.layers.2.mlp."
    base = {
        prefix + f"experts.{i}.{p}_proj.weight": torch.full(
            (6, 4) if p != "down" else (4, 6), float(3 * i + j)
        )
        for i in range(3)
        for j, p in enumerate(("gate", "up", "down"))
    }
    key = prefix + "shared_experts.up_proj.weight"
    base[key] = torch.randn(6, 4)
    mtp = "model.layers.46.mlp.experts.0.gate_proj.weight"
    packed, skipped = pack_experts({**base, mtp: torch.empty(0)}, 3, 46)
    assert packed[key] is base[key] and skipped == (mtp,)
    restored = unpack_experts(packed)
    assert base.keys() == restored.keys()
    for k in base:
        assert torch.equal(base[k], restored[k])


def test_phi_sambay_reader_positions_and_full_prefix():
    """Exercise the checkpoint layer ABI, including the pointwise GMU and aligned KV."""
    from torch import nn

    from lossslice.models.phi4 import Phi4Adapter

    class Layer(nn.Module):
        def __init__(self, cross, gmu):
            super().__init__()
            self.yoco_cross = cross
            self.use_mamba = gmu
            self.input_layernorm = nn.LayerNorm(8)
            self.post_attention_layernorm = nn.LayerNorm(8)
            self.mlp = nn.Linear(8, 8)
            self.resid_attn_dropout = self.resid_mlp_dropout = nn.Identity()

        def forward(self, h, *, ssm_output, yoco_key_values, use_cache):
            if not self.yoco_cross:
                return h, h.cos(), (h[:, None], h.sin()[:, None])
            if self.use_mamba:
                return h + h.sigmoid() * ssm_output, ssm_output, yoco_key_values
            z = self.attn(self.input_layernorm(h), yoco_key_values=yoco_key_values)[0]
            h = h + z
            return h + self.mlp(self.post_attention_layernorm(h)), ssm_output, yoco_key_values

        def attn(self, hidden_states, *, yoco_key_values, use_cache=False):
            h = hidden_states
            k, v = yoco_key_values
            n, m = h.size(1), k.size(2)
            mask = torch.arange(m)[None, :] <= torch.arange(m - n, m)[:, None]
            out = torch.nn.functional.scaled_dot_product_attention(h[:, None], k, v, attn_mask=mask)
            return out[:, 0], None, yoco_key_values

    core = nn.Module()
    core.embed_tokens = nn.Embedding(32, 8)
    core.layers = nn.ModuleList([Layer(False, False), Layer(True, True), Layer(True, False)])
    core.final_layernorm = nn.LayerNorm(8)
    adapter = Phi4Adapter(core, activation_checkpointing=True)
    ids = torch.arange(25)
    targets = (3, 4, 10, 16, 21)

    def dense(ids):
        h, ssm, kv = core.embed_tokens(ids[None]), None, None
        for layer in core.layers:
            h, ssm, kv = layer(h, ssm_output=ssm, yoco_key_values=kv, use_cache=False)
        return core.final_layernorm(h)[0]

    gold = torch.cat((dense(ids[:13])[[3, 4, 10]], dense(ids[13:])[[3, 8]]))
    w = torch.randn_like(gold)
    g = torch.autograd.grad((gold * w).sum(), core.embed_tokens.weight)[0]
    calls = []
    handle = core.layers[-1].mlp.register_forward_hook(lambda *args: calls.append(1))
    for mode in ("full", "suffix", "exact"):
        calls.clear()
        out = adapter(ids, (0, 13, 25), targets, mode=mode)
        torch.testing.assert_close(out, gold, atol=1e-6, rtol=0)
        assert len(calls) == 2  # one MLP call per supervised packed sample
        grad = torch.autograd.grad((out * w).sum(), core.embed_tokens.weight)[0]
        torch.testing.assert_close(grad, g, atol=2e-6, rtol=0)

    handle.remove()


def test_two_readers_share_first_global_projection():
    base = tiny("dense", "hysparse2").model
    model = Qwen3Adapter(base, "hysparse2", reader_sources=(1, 1))
    calls = []
    hooks = [
        layer.self_attn.k_proj.register_forward_hook(lambda mod, args, out, i=i: calls.append(i))
        for i, layer in enumerate(base.model.layers)
    ]
    try:
        model(torch.arange(13), (0, 13), (2, 10))
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == [0, 1, 2]


def test_empty_supervision_preserves_logits_shape():
    model = tiny("glm", "hysparse2")
    logits = model(torch.arange(12), (0, 6, 12), (), mode="suffix")
    assert logits.shape == (0, 71)
    logits.sum().backward()

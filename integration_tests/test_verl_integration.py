import os
from functools import partial

import pytest
import torch

pytest.importorskip("verl")


def test_weight_sync_keeps_full_storage_views_without_cloning():
    from verl.workers.rollout.sglang_rollout.utils import _compact_for_bucket

    from lossslice.integrations.verl import _rollout_weight_tensor

    backing = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    full_view = backing.view(20)
    assert _compact_for_bucket(full_view).data_ptr() != full_view.data_ptr()

    result = _compact_for_bucket(_rollout_weight_tensor(full_view))
    assert result.data_ptr() == full_view.data_ptr()
    assert result.untyped_storage().nbytes() == full_view.numel() * full_view.element_size()
    torch.testing.assert_close(result, full_view, rtol=0, atol=0)

    for view in (backing[:2], backing[1:], backing.T):
        assert _rollout_weight_tensor(view) is view
        compacted = _compact_for_bucket(view)
        assert compacted.data_ptr() != view.data_ptr()
        torch.testing.assert_close(compacted, view, rtol=0, atol=0)


@pytest.mark.parametrize("with_entropy", [False, True])
def test_packed_gemma_scores_same_native_tokens(monkeypatch, with_entropy):
    from transformers import Gemma4Config, Gemma4TextConfig
    from verl.utils.torch_functional import entropy_from_logits
    from verl.workers.engine import EngineRegistry

    from lossslice.integrations import verl as adapter
    from lossslice.integrations.verl import LossSliceFSDP2, PackedGemma4, align_rollout

    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "lossslice")
    monkeypatch.setattr(adapter, "PROJECTION_TILE_ROWS", 2)
    assert EngineRegistry.get_engine_cls("language_model", "fsdp2") is LossSliceFSDP2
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
        sliding_window=5,
        final_logit_softcapping=2.0,
        layer_types=["sliding_attention", "full_attention"] * 2,
    )
    cfg._attn_implementation = "sdpa"
    config = Gemma4Config(text_config=cfg.to_dict(), vision_config=None, audio_config=None)
    config._attn_implementation = "sdpa"
    torch.manual_seed(2026)
    model = PackedGemma4(config).eval()
    token_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
    ids = torch.nested.nested_tensor_from_jagged(token_ids, torch.tensor([0, 4, 8]))
    mask = torch.nested.nested_tensor_from_jagged(
        torch.tensor([1, 0, 1, 1], dtype=torch.bool), torch.tensor([0, 2, 4])
    )
    plan = align_rollout(ids, mask)
    assert plan.query_rows == (1, 5, 6)
    assert plan.gold.tolist() == [3, 7, 8]
    engine = object.__new__(LossSliceFSDP2)
    engine.compute_entropy_from_logits = entropy_from_logits
    score = partial(
        engine._score_rollout_tile,
        is_unit_temperature=False,
        entropy=with_entropy,
        sum_sq=with_entropy,
    )
    temperatures = torch.tensor([[0.7], [1.0], [1.3]])
    first = model(input_ids=token_ids[:4][None], use_cache=False).logits
    second = model(input_ids=token_ids[4:][None], use_cache=False).logits
    native = torch.cat((first[0, 1:2], second[0, 1:3]))
    reference = score(native, plan.gold, temperatures)

    def gradient(values):
        loss = sum(value.sum() for value in values.values())
        return torch.autograd.grad(loss, model.lm_head.weight)[0]

    reference_grad = gradient(reference)
    kwargs = dict(
        input_ids=token_ids[None],
        lossslice_rollout=plan,
        lossslice_temperature=temperatures,
        lossslice_score=score,
    )
    for mode in ("full", "suffix", "exact"):
        with torch.inference_mode():
            packed = model(**kwargs, lossslice_mode=mode)
            torch.testing.assert_close(packed, reference, atol=1e-5, rtol=0)
        packed = model(**kwargs, lossslice_mode=mode)
        torch.testing.assert_close(gradient(packed), reference_grad, atol=2e-5, rtol=0)


@pytest.mark.parametrize("with_processor", [False, True])
def test_gemma_browser_keeps_sampled_actions(with_processor):
    model_path = os.environ.get("LOSSSLICE_TEST_GEMMA4")
    if not model_path:
        pytest.skip("requires the frozen Gemma 4 tokenizer and configuration")

    from transformers import AutoProcessor, AutoTokenizer, GenerationConfig
    from verl.utils.tokenizer.continuous_token_check import (
        _stop_token_ids,
        check_continuous_token_builder,
    )
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

    import lossslice.integrations.openresearcher  # noqa: F401

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    processor = (
        AutoProcessor.from_pretrained(model_path, local_files_only=True) if with_processor else None
    )
    generation = GenerationConfig.from_pretrained(model_path, local_files_only=True)
    builder = create_continuous_token_builder(
        tokenizer, processor=processor, hf_model_type="gemma4"
    )
    checks = check_continuous_token_builder(
        builder, stop_token_ids=_stop_token_ids(tokenizer, generation)
    )
    assert {item.case for item in checks if item.status == "skipped"} == {
        "tool.merge_at5.tool_tool",
        "tool_reasoning.merge_at5.tool_tool",
    }
    assert all(item.status in {"match", "history", "skipped"} for item in checks)

    messages = [{"role": "user", "content": "Find evidence about Seattle weather."}]
    runtime = builder.build_initial_tokens(messages)
    mask, logprobs = [], []
    for action, arguments in [
        ("search", {"topn": 2, "query": "Seattle weather"}),
        ("open", {"id": 1, "page": 0}),
    ]:
        name = f"browser.{action}"
        # The model emits the argument order, and the template can sort it.
        fields = [
            f'{key}:<|"|>{value}<|"|>' if isinstance(value, str) else f"{key}:{value}"
            for key, value in arguments.items()
        ]
        sampled = tokenizer.encode(
            "Check the evidence. <|tool_call>call:"
            + name
            + "{"
            + ",".join(fields)
            + "}<tool_call|>",
            add_special_tokens=False,
        )
        runtime = runtime + sampled
        mask = mask + [1] * len(sampled)
        logprobs = logprobs + [-0.125 - index / 100 for index in range(len(sampled))]
        messages.append(
            {
                "role": "assistant",
                "content": "Check the evidence.",
                "tool_calls": [
                    {"type": "function", "function": {"name": name, "arguments": arguments}}
                ],
            }
        )
        updated = messages + [{"role": "tool", "name": name, "content": "A relevant document."}]
        merged = builder.merge_context_tokens(messages, updated, runtime)
        assert merged.token_ids[: len(runtime)] == runtime
        assert merged.removed_prefix_token_count == 0
        appended = tokenizer.decode(merged.token_ids[len(runtime) :])
        assert appended.startswith("<|tool_response>")
        assert "A relevant document." in appended
        assert "Check the evidence." not in appended
        aligned_mask, aligned_logprobs = builder.align_response_metadata(merged, mask, logprobs)
        assert aligned_mask == mask + [0] * merged.appended_token_count
        assert aligned_logprobs == logprobs + [0.0] * merged.appended_token_count
        messages, runtime = updated, merged.token_ids
        mask, logprobs = aligned_mask, aligned_logprobs

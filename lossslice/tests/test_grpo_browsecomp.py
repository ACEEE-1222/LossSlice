import asyncio
import json
from io import BytesIO

import pytest
import torch
from safetensors.torch import save_file

from lossslice.eval import grading, openresearcher_reward
from lossslice.integrations.gemma_row_sync import ROW_MARKER, ROW_WEIGHTS, load_rows
from lossslice.integrations.grpo_resume import rotate_native_checkpoint, select_resume_step
from lossslice.trainers.telemetry import write_json


@pytest.mark.parametrize("interval", [4, 8])
def test_native_only_resume_and_rotation_preserve_hf_exports(tmp_path, interval):
    checkpoints = tmp_path / "checkpoints"
    last = 16 + interval
    for step in (*range(interval, 16, interval), 16, last):
        folder = checkpoints / f"global_step_{step}"
        actor = folder / "actor"
        hf = actor / "huggingface"
        hf.mkdir(parents=True)
        write_json(hf / "config.json", {"model_type": "gemma4"})
        for stem in ("model", "optim", "extra_state"):
            (actor / f"{stem}_world_size_1_rank_0.pt").write_bytes(b"state")
        (folder / "data.pt").write_bytes(b"data")
        queue = folder / "transfer_queue"
        queue.mkdir()
        (queue / "state").write_bytes(b"queue")
        if step == 16:
            save_file({"param": torch.tensor([1.0])}, hf / "model.safetensors")
            write_json(
                hf / "model.safetensors.index.json", {"weight_map": {"param": "model.safetensors"}}
            )

    marker = checkpoints / "latest_checkpointed_iteration.txt"
    marker.write_text(str(last))
    write_json(tmp_path / "run_manifest.json", {"save_interval": interval})
    rows = [
        {"step": step, "cumulative_wall_s": step, "t_checkpoint_save_s": int(step % interval == 0)}
        for step in range(1, last + 1)
    ]
    ledger = tmp_path / "rl_iter_metrics.jsonl"
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows[:-1]))
    assert select_resume_step(tmp_path, 1) == 16
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert select_resume_step(tmp_path, 1) == last
    rotate_native_checkpoint(checkpoints, last, 1, interval=interval)
    assert all(
        not (checkpoints / f"global_step_{i}").exists() for i in range(interval, 16, interval)
    )
    assert (checkpoints / "global_step_16/actor/huggingface/model.safetensors").is_file()
    assert (checkpoints / f"global_step_{last}/data.pt").is_file()


@pytest.mark.parametrize("key", ROW_WEIGHTS)
def test_bounded_gemma_loader_rebuilds_rows_without_replacing_parameter(key):
    layer = torch.nn.Module()
    layer.language_model = torch.nn.Module()
    leaf = key.split(".")[-2]
    embedding = torch.nn.Embedding(12, 3, dtype=torch.bfloat16)
    layer.language_model.add_module(leaf, embedding)
    reference = torch.arange(36).reshape(12, 3).to(torch.bfloat16)
    initial_ptr = embedding.weight.data_ptr()
    for offset, rows in enumerate(reference.view(3, 4, 3).split(2, dim=1)):
        load_rows(layer, [(key + ROW_MARKER + str(offset * 2), rows.contiguous())])
    assert embedding.weight.data_ptr() == initial_ptr
    assert torch.equal(embedding.weight.view(torch.int16), reference.view(torch.int16))
    with pytest.raises(ValueError, match="invalid Gemma row payload"):
        load_rows(layer, [(key + ROW_MARKER + "4", rows.contiguous())])


@pytest.mark.parametrize(("configured", "expected"), [(None, 120), ("1800", 1800)])
def test_openresearcher_cpu_gate_wait_uses_reward_http_timeout(monkeypatch, configured, expected):
    endpoint = "http://127.0.0.1:31439/v1/chat/completions"
    monkeypatch.setenv("OPENRESEARCHER_JUDGE", endpoint)
    monkeypatch.setattr(
        openresearcher_reward, "_rubric", lambda: "{question} {correct_answer} {response}"
    )
    if configured is None:
        monkeypatch.delenv("OPENRESEARCHER_JUDGE_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("OPENRESEARCHER_JUDGE_TIMEOUT_S", configured)

    def response(request, *, timeout):
        assert request.full_url == endpoint and timeout == expected
        payload = json.loads(request.data)
        assert payload["temperature"] == 0 and payload["max_tokens"] == 384
        return BytesIO(b'{"choices":[{"message":{"content":"Correct: Yes"}}]}')

    monkeypatch.setattr(grading, "urlopen", response)
    result = asyncio.run(
        openresearcher_reward.reward(
            data_source="frozen",
            solution_str="",
            ground_truth="Paris",
            extra_info={"question": "Capital of France?", "browser_final_answer": "Paris, France"},
        )
    )
    assert result["score"] == 1.0


@pytest.mark.parametrize("retry_text", ["- **Correct:** **No**", "No explicit verdict here"])
def test_judge_retries_missing_verdict_without_guessing(monkeypatch, caplog, retry_text):
    sent = []
    endpoint = "http://127.0.0.1:31439/v1/chat/completions"

    def response(request, *, timeout):
        assert request.full_url == endpoint and timeout == 1800
        sent.append(json.loads(request.data))
        content = ["Reasoning without a verdict", retry_text][len(sent) - 1]
        return BytesIO(
            json.dumps(
                {
                    "choices": [{"finish_reason": "length", "message": {"content": content}}],
                    "usage": {"completion_tokens": sent[-1]["max_tokens"]},
                }
            ).encode()
        )

    monkeypatch.setattr(grading, "urlopen", response)
    args = (
        endpoint,
        "{question} | {correct_answer} | {response}",
        "Capital of France?",
        "Paris",
        "Lyon",
    )
    if retry_text.startswith("-"):
        assert grading.judge_answer(*args, request_timeout_s=1800)[0] is False
    else:
        with pytest.raises(ValueError, match="either response"):
            grading.judge_answer(*args, request_timeout_s=1800)
    assert [request["max_tokens"] for request in sent] == [384, 768]
    original, retry = [request["messages"][0]["content"] for request in sent]
    assert retry == original
    assert "finish_reason=length" in caplog.text
    assert "Capital of France?" not in caplog.text

"""Check numerical parity and saved activations for layer-level replay."""

import pytest
import torch

from .test_real_models_cpu import tiny


@pytest.mark.parametrize("kind", ["dense", "moe", "glm"])
@pytest.mark.parametrize("family", ["hysparse2", "deepseek_v41"])
def test_checkpoint_replays_real_layers(kind, family):
    torch.manual_seed(58)
    model = tiny(kind, family)
    ids = torch.arange(32)
    w = torch.randn(3, 71)

    def capture(enabled):
        model.zero_grad(set_to_none=True)
        model.activation_checkpointing = enabled
        held = []

        def pack(tensor):
            held.append(tensor.numel() * tensor.element_size())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            logits = model(ids, (0, 15, 32), (5, 12, 30))
        (logits * w).sum().backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return logits.detach(), grads, sum(held)

    full, expected, original = capture(False)
    replay, grads, saved = capture(True)
    assert expected.keys() == grads.keys()
    error = max((expected[n] - grads[n]).abs().max().item() for n in grads)
    torch.testing.assert_close(replay, full, rtol=0, atol=1e-6)
    print("checkpoint", kind, family, "gradient", error, "saved_bytes", original, saved)
    assert error < 1e-6 and saved < original


def test_environment_and_portable_protocol(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from lossslice.config import load_experiment
    from lossslice.eval import load_protocol

    yaml = Path(__file__).parents[1] / "configs/replay_convergence.yaml"
    monkeypatch.delenv("LOSSLICE_ROOT", raising=False)
    assert load_experiment(yaml).checkpoint.startswith("./models/")
    monkeypatch.setenv("LOSSLICE_ROOT", str(tmp_path))
    assert load_experiment(yaml).exact_reference
    assert Path(load_experiment(yaml).checkpoint).is_relative_to(tmp_path)
    (tmp_path / "selection.json").write_text(
        json.dumps({"pilot": ["x"], "formal": ["y"], "release": {"revision": "fixed"}})
    )
    monkeypatch.setenv("LOSSLICE_PROTOCOL_DIR", str(tmp_path))
    assert load_protocol(name="humanevalfix").cases == ("y",)


def test_reference_mode_changes_approximate_replay_only(tmp_path):
    from dataclasses import replace

    from lossslice.trainers import run_rl

    from .test_trainers_and_eval import experiment, factory, samples

    cfg = experiment(
        tmp_path,
        task="grpo",
        families=["deepseek_v41"],
        arms=["balanced"],
        replay=["b0"],
        steps=1,
        epochs=1,
        group_size=2,
    )
    data = samples()
    local = run_rl(cfg, factory, data)[0]
    dense = run_rl(replace(cfg, exact_reference=True), factory, data)[0]
    assert local["ratio"] == pytest.approx(1, abs=1e-7)
    assert abs(local["kl"]) < 1e-7
    assert dense["kl"] > 1e-5
    print("bounded reference", "sparse_kl", local["kl"], "dense_kl", dense["kl"])

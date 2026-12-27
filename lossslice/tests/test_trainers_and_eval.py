"""CPU training, packing, and evaluation."""

import pytest
import torch

from .test_real_models_cpu import tiny


def experiment(tmp_path, **updates):
    from dataclasses import replace

    from lossslice.config import Experiment

    base = Experiment(
        "sft",
        "qwen3",
        "tiny",
        "test",
        str(tmp_path / "steps.jsonl"),
        ["hysparse2"],
        ["full"],
        ["exact"],
        2,
        lr=0.0003,
        chunk=2,
    )
    return replace(base, **updates)


def samples():
    result = []
    for i in range(4):
        ids = [0, 1, 2, 3] + [(j + i * 3) % 71 for j in range(274)]
        labels = [token if j in (0, 5, 263, 271) else -100 for j, token in enumerate(ids)]
        result.append(
            dict(
                input_ids=ids,
                labels=labels,
                reward=float(i % 2),
                group_id=i // 2,
                returns=[float(i % 2)] * len(ids),
            )
        )
    return result


def factory(cfg, family):
    return tiny({"qwen3": "dense", "glm4_moe": "glm", "qwen3_moe": "moe"}[cfg.model], family)


@pytest.mark.parametrize("kind", ["qwen3", "qwen3_moe", "glm4_moe"])
def test_sft_four_arms_two_updates_and_gate(tmp_path, kind):
    from lossslice.eval.parity_gate import run_gate
    from lossslice.trainers.sft import run_sft

    cfg = experiment(tmp_path, model=kind, arms=["full", "suffix", "unbalanced", "balanced"])
    data = samples()
    logs = run_sft(cfg, factory, data)
    assert len(logs) == 8 and all(e["seconds"] > 0 for e in logs)
    loss = torch.tensor([r["loss"] for r in logs]).view(4, 2)
    torch.testing.assert_close(loss, loss[:1].expand_as(loss), rtol=0, atol=2e-5)
    from dataclasses import replace

    gate = replace(cfg, families=["hysparse2", "deepseek_v41"])
    assert all(x["passed"] for x in run_gate(gate, factory, data))


@pytest.mark.parametrize("kind", ["qwen3", "glm4_moe"])
def test_grpo_two_steps_matches_frozen_and_replay_budgets(tmp_path, kind):
    from lossslice.trainers.rl import run_rl

    cfg = experiment(
        tmp_path,
        task="grpo",
        model=kind,
        families=["deepseek_v41"],
        arms=["balanced"],
        replay=["b0", "b128", "exact"],
        group_size=2,
        epochs=2,
    )
    logs = run_rl(cfg, factory, samples())
    assert len(logs) == 12 and {r["replay"] for r in logs} == set(cfg.replay)
    for replay in cfg.replay:
        runs = [r for r in logs if r["replay"] == replay]
        if replay == "exact":
            assert runs[0]["ratio"] == pytest.approx(1, abs=1e-6)
        assert runs[-1]["epoch"] == 1 and torch.isfinite(torch.tensor(runs[-1]["loss"]))
        print("learner", kind, replay, "last_loss", runs[-1]["loss"], "last_kl", runs[-1]["kl"])


def test_prefix_arm_is_executed_and_ppo_value_updates(tmp_path):
    from lossslice.trainers.rl import run_rl

    m = tiny("dense", "hysparse2")
    ids = torch.tensor([1, 2, 3, 8, 2, 1, 2, 3, 5, 7])
    a = m(ids, (0, 5, 10), (3, 8))
    b = m(ids, (0, 5, 10), (3, 8), prefix_length=3)
    params = tuple(m.parameters())
    for x, y in zip(
        torch.autograd.grad(a.sum(), params, allow_unused=True),
        torch.autograd.grad(b.sum(), params, allow_unused=True),
        strict=True,
    ):
        if x is not None:
            torch.testing.assert_close(x, y, rtol=3e-5, atol=8e-6)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    data = samples()
    for r in data:
        r["advantages"] = [(-1.0) ** j for j in range(len(r["labels"]))]
        r["ref_logprob"] = [-4.3] * len(r["labels"])
    cfg = experiment(
        tmp_path,
        task="ppo",
        arms=["auto"],
        group_size=2,
        epochs=4,
        costs=[1.0, 1.0, 0.0, 0.0],
        prefix=4,
    )
    from dataclasses import replace

    from lossslice.eval.parity_gate import run_gate

    assert all(r["passed"] for r in run_gate(cfg, factory, data))
    sweep = run_rl(replace(cfg, steps=1, reuse_epochs=[1, 2, 4]), factory, data)
    assert [r["reuse_epochs"] for r in sweep] == [1, 2, 2, 4, 4, 4, 4]
    log = run_rl(cfg, factory, data)
    assert len(log) == 8 and all(e["scheduled"] == "combined" for e in log)
    assert log[0]["loss"] != log[-1]["loss"]


def test_yaml_matrix_boundary_and_frozen_protocol(tmp_path):
    from pathlib import Path

    from lossslice.config import load_experiment
    from lossslice.eval.boundary_probe import boundary_probe
    from lossslice.eval.coding_sandbox import Protocol, paired_table

    root = Path(__file__).resolve().parents[1] / "configs"
    configs = [load_experiment(p) for p in root.glob("*.yaml") if p.name != "reference.yaml"]
    assert len(configs) == 5 and {c.model for c in configs} == {"qwen3", "qwen3_moe", "glm4_moe"}
    cfg = next(root.glob("sft*.yaml")).read_text().replace("cp: 8", 'cp: "8"')
    path = tmp_path / "wrong.yaml"
    path.write_text(cfg)
    with pytest.raises(ValueError):
        load_experiment(path)
    empty = torch.zeros(5, 4)
    plus = empty.clone()
    plus[:, 1] = 5
    result = boundary_probe(
        empty, plus, torch.ones(5, dtype=torch.long), torch.tensor([0, 8, 9, 128, 129])
    )
    assert all(v["spikes"] == v["flips"] == v["count"] == 1 for v in result.values())
    p = Protocol("test", "fixed", ("a", "b", "c", "d"), {})
    table = paired_table(
        p, dict(a=False, b=True, c=True, d=False), dict(a=False, b=False, c=True, d=True)
    )
    assert table["full_rows_sliced_columns_fail_pass"] == [[1, 1], [1, 1]]


def test_dummy_key_flex_backward_and_cached_mask(monkeypatch):
    from lossslice.ops import masks

    qrows = torch.tensor([1, -1, 8, -1])
    krows = torch.arange(10)
    segments = torch.zeros(10, dtype=torch.long)
    mask = masks.flex_mask(qrows, krows, segments, torch.tensor(-1), block=4)

    def forbidden(*args, **kwargs):
        raise AssertionError("mask was rebuilt")

    monkeypatch.setattr(masks, "flex_mask", forbidden)
    q, k, v = [torch.randn(1, 2, n, 8, requires_grad=True) for n in (4, 10, 10)]
    out = masks.sparse_attention(q, k, v, qrows, krows, segments, block_mask=mask)
    assert not out[:, :, 1::2].count_nonzero()
    out.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))
    assert not q.grad[:, :, 1::2].count_nonzero()
    gradients = [t.grad.clone() for t in (q, k, v)]
    for t in (q, k, v):
        t.grad = None
    valid = torch.tensor([0, 2])
    clean = masks.sparse_attention(q[:, :, valid], k, v, qrows[valid], krows, segments)
    clean.sum().backward()
    for t, g in zip((q, k, v), gradients, strict=True):
        torch.testing.assert_close(t.grad, g, rtol=0, atol=1e-6)


def test_installed_training_and_gate_entry_points(tmp_path, monkeypatch):
    import json
    import sys
    from dataclasses import asdict

    import yaml

    from lossslice.scripts import run_gate, run_rl, run_sft

    ckpt, data = tmp_path / "checkpoint", tmp_path / "data.json"
    tiny("dense", "hysparse2").model.save_pretrained(ckpt)
    data.write_text(json.dumps(samples()))
    cfg = experiment(tmp_path, checkpoint=str(ckpt), data=str(data), steps=2, group_size=2)
    for module, task in [(run_sft, "sft"), (run_rl, "grpo"), (run_gate, "sft")]:
        path = tmp_path / (task + "-cli.yaml")
        path.write_text(yaml.safe_dump(dict(asdict(cfg), task=task)))
        args = ["run", "--config", str(path)]
        if module is run_gate:
            args.extend(["--report", str(tmp_path / "gate.json")])
        monkeypatch.setattr(sys, "argv", args)
        module.main()
    from lossslice.eval.parity_gate import verified_gate

    assert verified_gate(tmp_path / "gate.json", cfg.families[0])["passed"]
    logs = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert len(logs) == 5 and logs[-1]["passed"]


def test_reference_scoring_paths_and_exact_call_counts(tmp_path, monkeypatch):
    from dataclasses import replace

    from lossslice.trainers import rl

    original = rl.hidden_rows
    calls = []

    def traced(model, batch, arm, replay, parallel, prefix=0):
        calls.append((arm, torch.is_grad_enabled()))
        return original(model, batch, arm, replay, parallel, prefix)

    monkeypatch.setattr(rl, "hidden_rows", traced)
    cfg = experiment(tmp_path, task="grpo", arms=["balanced"], group_size=2, epochs=2)
    data = samples()
    logs = []
    for exact in (False, True):
        calls.clear()
        records = rl.run_rl(replace(cfg, exact_reference=exact), factory, data)
        expected = [("full", False)] * 2 if exact else [("balanced", False)]
        expected += [("balanced", True)] * 2
        assert calls == expected * 2
        print("ref_scoring exact", exact, "calls_per_batch", expected)
        logs.append(
            torch.tensor([[r[k] for k in ("loss", "ratio", "kl", "grad_norm")] for r in records])
        )
    torch.testing.assert_close(logs[0], logs[1], rtol=0, atol=1e-6)
    for row in data:
        row["ref_logprob"] = row["old_logprob"] = [-4.3] * len(row["labels"])
    calls.clear()
    rl.run_rl(replace(cfg, exact_reference=True), factory, data)
    assert calls == [("balanced", True)] * 4

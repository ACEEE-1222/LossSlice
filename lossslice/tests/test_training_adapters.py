import json
import struct
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch import nn

from lossslice.eval.boundary_probe import boundary_sums
from lossslice.integrations.retrieval import Reranker, flat_vectors
from lossslice.scripts.export_gemma import export_weights
from lossslice.scripts.export_gemma import main as export_gemma
from lossslice.scripts.run_moe import experiment
from lossslice.trainers.moe_learner import Strategy, objective, score_frozen
from lossslice.trainers.optimizer import CompactAdamW
from lossslice.trainers.runtime import Packed, Parallel
from lossslice.trainers.telemetry import PhaseTrace, prepare_output


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, packed, parallel, **options):
        self.calls.append(options)
        return torch.zeros(len(packed.targets), device=packed.ids.device)


def test_frozen_scores_time_separate_paths():
    sample = {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}
    batch = Packed.build([sample], "cpu")
    actor, ref = Scorer(), Scorer()
    strategy = Strategy("replay", True, 128)
    advantage = torch.tensor([1.0, -1.0])
    frozen = score_frozen(actor, batch, Parallel(), strategy, advantage, reference=ref)
    assert [entry["mode"] for entry in actor.calls + ref.calls] == ["replay", "replay"]
    assert [entry["replay_radius"] for entry in actor.calls + ref.calls] == [128, 128]
    assert frozen.old_seconds > 0 and frozen.ref_seconds > 0
    loss, stats = objective(torch.zeros(2), torch.arange(2), frozen)
    torch.testing.assert_close(loss, -advantage)
    torch.testing.assert_close(stats["clip_fraction"], torch.tensor(0.0))

    actor.calls.clear()
    score_frozen(actor, batch, Parallel(), strategy, advantage, exact_reference=True)
    assert [entry["mode"] for entry in actor.calls] == ["full", "full"]
    assert all(entry["replay_radius"] is None for entry in actor.calls)


def test_moe_experiment_enables_expert_sharding():
    args = Namespace(
        task="grpo",
        model="glm4_moe",
        checkpoint="/models",
        data="/data",
        out="/out",
        families=("hysparse2",),
        repeat=2,
        cp=8,
    )
    cfg = experiment(args)
    assert cfg.cp == cfg.ep == 8
    assert cfg.parallel_hook == "lossslice.ops.experts:shard_experts"


def test_telemetry_preserves_existing_arm(tmp_path):
    path = tmp_path / "arm"
    prepare_output(path, {"manifest.json": {"seed": 7}})
    with pytest.raises(RuntimeError, match="exists"):
        prepare_output(path, {"manifest.json": {"seed": 9}})
    assert json.loads((path / "manifest.json").read_text()) == {"seed": 7}

    trace = PhaseTrace(torch.device("cpu"))
    trace.mark("before")
    a = torch.tensor(2.0, requires_grad=True)
    (b,) = trace.anchor("grad", a.square())
    b.backward()
    torch.testing.assert_close(a.grad, torch.tensor(4.0))
    assert trace.elapsed("before", "grad") > 0


def test_compact_adamw_keeps_bf16_slots_and_master_weight():
    weight = nn.Parameter(torch.tensor([0.125, -0.5], dtype=torch.float32))
    ref = nn.Parameter(weight.detach().clone())
    compact = CompactAdamW([weight], 1e-3, chunk=1)
    exact = torch.optim.AdamW([ref], 1e-3)
    for _ in range(3):
        weight.grad = torch.tensor([0.5, -0.25])
        ref.grad = weight.grad.clone()
        compact.step()
        exact.step()
    assert weight.dtype == torch.float32
    assert compact.state[weight]["exp_avg"].dtype == torch.bfloat16
    torch.testing.assert_close(weight, ref, atol=2e-5, rtol=0)


def check_offloaded_moments(device):
    base = nn.Parameter(torch.linspace(-0.75, 0.75, 13, device=device))
    offloaded = nn.Parameter(base.detach().clone())
    resident = CompactAdamW([base], 1e-3, chunk=4)
    offload = CompactAdamW([offloaded], 1e-3, chunk=4, moments_on_cpu=True)
    for update in range(4):
        gradient = torch.linspace(-0.2, 0.9, 13, device=device) + 0.125 * update
        base.grad = gradient.clone()
        offloaded.grad = gradient.clone()
        resident.step()
        offload.step()
        torch.testing.assert_close(base, offloaded, atol=0, rtol=0)
        for key in ("exp_avg", "exp_avg_sq"):
            moment = offload.state[offloaded][key]
            assert moment.device.type == "cpu" and moment.dtype == torch.bfloat16
            torch.testing.assert_close(moment, resident.state[base][key].cpu(), atol=0, rtol=0)
        if update == 1:
            restored = CompactAdamW([offloaded], 1e-3, chunk=4, moments_on_cpu=True)
            restored.load_state_dict(offload.state_dict())
            offload = restored
    assert offloaded.device.type == device and offloaded.grad.device == offloaded.device


def test_compact_adamw_cpu_moments_preserve_updates():
    check_offloaded_moments("cpu")


def test_flat_index_and_exact_rerank(tmp_path):
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    index = tmp_path / "vectors.faiss"
    index.write_bytes(
        struct.pack("<4siq", b"IxFI", 2, 3)
        + bytes(21)
        + struct.pack("<Q", vectors.size)
        + vectors.tobytes()
    )
    mapped = flat_vectors(index)
    np.testing.assert_array_equal(mapped, vectors)
    runner = Reranker(mapped, 2, 3, torch.device("cpu"))
    ids, _, _ = runner.search(np.array([1, 0], dtype=np.float32), 3)
    assert list(ids) == [0, 2, 1]


def test_boundary_stats_keep_upward_and_two_sided_spikes_separate():
    reference = torch.zeros(2, 4)
    revised = torch.tensor([[4.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0]])
    totals = boundary_sums(reference, revised, torch.tensor([0, 0]), torch.tensor([1, 9]))
    assert totals[:, 0].tolist() == [1, 1, 0, 0]
    assert totals[:, 3].tolist() == [1, 0, 0, 0]
    assert totals[:, 4].tolist() == [1, 1, 0, 0]


def test_export_gemma_keeps_frozen_tensors_and_tied_text_weights(tmp_path, monkeypatch):
    base, epoch, out = (tmp_path / name for name in ("base", "epoch", "exported"))
    base.mkdir()
    original = torch.zeros(4, 2, dtype=torch.bfloat16)
    vision = torch.tensor([2.0])
    embed = "model.language_model.embed_tokens.weight"
    save_file({embed: original, "model.vision_tower.weight": vision}, base / "model.safetensors")
    updated = torch.ones_like(original, dtype=torch.float32)
    text = {
        "adapter.core.embed_tokens.weight": updated,
        "adapter.lm_head.weight": updated.clone(),
    }
    dcp.save({"model": text}, checkpoint_id=epoch, no_dist=True)
    monkeypatch.setattr(
        sys, "argv", ["export_gemma", "--base", str(base), "--epoch", str(epoch), "--out", str(out)]
    )
    export_gemma()
    weights = load_file(out / "model.safetensors")
    torch.testing.assert_close(weights[embed], updated.bfloat16())
    torch.testing.assert_close(weights["model.vision_tower.weight"], vision)
    direct = tmp_path / "direct"
    export_weights(base, direct, text, source={"source_epoch": 3})
    assert (out / "model.safetensors").read_bytes() == (direct / "model.safetensors").read_bytes()
    assert json.loads((direct / "export_manifest.json").read_text())["source_epoch"] == 3

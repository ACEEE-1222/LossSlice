"""Cross-check prepared examples, replay positions and evaluation shards."""

import gzip
import json

import pytest
import torch

from lossslice.integrations.rollout import align_rollout
from lossslice.scripts.prepare_gemma_packs import build, pack
from lossslice.scripts.shard_swebench import merge, prepare
from lossslice.trainers.pack_plan import read_plan
from lossslice.trainers.runtime import Packed


def test_plan_roundtrip_across_ranks(tmp_path):
    data = tmp_path / "train.jsonl.gz"
    with gzip.open(data, "wt") as f:
        for size in [7, 2, 5, 3, 6, 1, 4, 2]:
            ids = list(range(size + 1))
            f.write(json.dumps(dict(input_ids=ids, labels=[-100] * size + [ids[-1]])) + "\n")
    for folder in ("plan", "repeat"):
        stats = build(data, tmp_path / folder, cap=10, ranks=2, epochs=3)
        assert stats["target_tokens_per_epoch"] == 8
    plan = tmp_path / "plan"
    assert (plan / "steps.jsonl").read_bytes() == (tmp_path / "repeat" / "steps.jsonl").read_bytes()
    covered = {epoch: [] for epoch in (1, 2, 3)}
    for rank in range(2):
        schedule, _, records = read_plan(data, plan, 2, rank)
        for step in schedule:
            group = step["dp_ranks"][rank]
            rows = group["record_indices"]
            covered[step["epoch"]].extend(rows)
            batch = Packed.build([records[i] for i in rows], "cpu")
            assert len(batch.ids) == group["tokens"] <= 10
            assert len(batch.targets) == group["targets"]
            assert batch.targets == tuple(b - 2 for b in batch.offsets[1:])
    assert all(sorted(ids) == list(range(8)) for ids in covered.values())


def test_packs_preserve_samples_when_rounding_up_to_full_steps():
    packed = pack([(3, 1)] * 5, cap=6, ranks=2)
    assert len(packed) == 4
    assert sorted(i for group in packed for i in group["record_indices"]) == list(range(5))
    with pytest.raises(ValueError, match="exceeds"):
        pack([(7, 1)], cap=6, ranks=1)
    with pytest.raises(ValueError, match="without splitting"):
        pack([(6, 1)] * 3, cap=6, ranks=2)


def test_rollout_shifts_response_tokens_once():
    def jagged(rows):
        return torch.nested.nested_tensor([torch.tensor(r) for r in rows], layout=torch.jagged)

    tokens = jagged([[8, 9, 10, 11, 12], [3, 4, 5]])
    plan = align_rollout(tokens, jagged([[1, 0, 1], [0, 1]]))
    assert plan.offsets == (0, 5, 8)
    assert plan.query_rows == (1, 3, 6)
    assert plan.destination.tolist() == [1, 3, 6]
    assert plan.gold.tolist() == [10, 12, 5]
    with pytest.raises(ValueError, match="at least one action"):
        align_rollout(tokens, jagged([[0], [0]]))


def test_merge_restores_panel_order_and_keeps_empty_patches(tmp_path):
    instances = tmp_path / "instances.json"
    keys = ["case-3", "case-1", "case-2"]
    instances.write_text(json.dumps([{"instance_id": key} for key in keys]))
    out = tmp_path / "results"
    prepare(instances, out, ["http://localhost:7001/v1", "http://localhost:7002/v1"])
    with pytest.raises(ValueError, match="missing"):
        merge(out)
    for i, key in enumerate(keys):
        case = out / f"replica-{i % 2}" / "trajectories" / key
        case.mkdir(parents=True)
        patch = "modified" if i else None
        (case / f"{key}.pred").write_text(json.dumps(dict(instance_id=key, model_patch=patch)))
    merge(out)
    preds = json.loads((out / "preds.json").read_text())
    assert list(preds) == keys
    assert preds[keys[0]]["model_patch"] == ""

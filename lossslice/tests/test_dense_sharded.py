"""Verify Dense weight sharding and loss normalization across both DP and CP."""

import gzip
import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Qwen3Config, Qwen3ForCausalLM

from lossslice.config import Experiment
from lossslice.eval.parity_gate import run_gate
from lossslice.models.loader import ShardedPolicy, load_sharded_checkpoint
from lossslice.scripts.run_moe import verified_gate
from lossslice.trainers.benchmark_data import supervised_panel
from lossslice.trainers.moe_learner import Strategy, train_step
from lossslice.trainers.runtime import Packed, Parallel, load_model


def _example(length: int, supervised: tuple[int, ...]) -> dict:
    return {
        "input_ids": list(range(length)),
        "labels": [i if i in supervised else -100 for i in range(length)],
    }


def _dense_worker(rank: int, workdir: str, mlp_tile_rows: int, checkpoint_layers: int) -> None:
    path = Path(workdir)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="4")
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=4,
        init_method=(path / "pg").as_uri(),
        timeout=timedelta(seconds=60),
    )
    try:
        cfg = Experiment(
            "sft",
            "qwen3",
            str(path / "checkpoint"),
            "",
            "",
            ["hysparse2", "deepseek_v41"],
            ["full"],
            ["exact"],
            1,
            cp=2,
            ep=1,
            fsdp=True,
            lr=1e-3,
            activation_checkpointing=bool(mlp_tile_rows),
        )
        parallel = Parallel.setup(cfg)
        examples = [_example(29, (2, 5, 7, 19, 25, 27)), _example(37, (5, 13, 20, 28, 34))]
        global_batch = Packed.build(examples, "cpu")
        local_batch = Packed.build([examples[parallel.dp_rank]], "cpu")
        recipe = Strategy("exact", True)
        for family in cfg.families:
            policy, local_elements = load_sharded_checkpoint(
                cfg,
                family,
                parallel,
                dtype=torch.float32,
                mlp_tile_rows=mlp_tile_rows,
                decoder_checkpoint_layers=checkpoint_layers,
            )
            dense = ShardedPolicy(load_model(cfg, family))
            assert parallel.full_shard_mesh.size() == 4
            assert not parallel.expert_parameters
            assert local_elements < sum(p.numel() for p in dense.parameters())
            baseline_optimizer = torch.optim.SGD(dense.parameters(), lr=cfg.lr)
            policy_optimizer = torch.optim.SGD(policy.parameters(), lr=cfg.lr)
            expected = train_step(dense, global_batch, Parallel(), baseline_optimizer, recipe)
            actual = train_step(policy, local_batch, parallel, policy_optimizer, recipe)
            assert abs(actual["train_loss"] - expected["train_loss"]) < 1e-5
            assert abs(actual["grad_norm"] - expected["grad_norm"]) < 2e-5
            for (name, param), (ref_name, ref) in zip(
                policy.named_parameters(), dense.named_parameters(), strict=True
            ):
                assert name == ref_name
                torch.testing.assert_close(param.full_tensor(), ref, atol=2e-6, rtol=1e-5, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.fixture
def dense_checkpoint(tmp_path):
    torch.manual_seed(206)
    config = Qwen3Config(
        vocab_size=73,
        hidden_size=32,
        intermediate_size=52,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
    )
    path = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(path, max_shard_size="12KB")
    return path


@pytest.mark.parametrize(("mlp_tile_rows", "checkpoint_layers"), [(0, 1), (8, 1), (8, 2)])
def test_dense_full_sharding_matches_unsharded_update(
    dense_checkpoint, mlp_tile_rows, checkpoint_layers
):
    mp.spawn(
        _dense_worker,
        args=(str(dense_checkpoint.parent), mlp_tile_rows, checkpoint_layers),
        nprocs=4,
        join=True,
    )


def test_dense_gate_is_accepted_by_sharded_benchmark(tmp_path, dense_checkpoint):
    cfg = Experiment(
        "sft",
        "qwen3",
        str(dense_checkpoint),
        "",
        str(tmp_path / "raw.jsonl"),
        ["hysparse2", "deepseek_v41"],
        ["balanced"],
        ["exact"],
        1,
    )
    reports = run_gate(cfg, samples=[_example(29, (2, 5, 19, 27))])
    assert all(report["passed"] for report in reports)
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(reports))
    for family in cfg.families:
        assert verified_gate(gate, family)["passed"]


def test_long_dense_timing_can_use_separate_short_holdout(tmp_path):
    for length, count in ((16, 6), (32, 4)):
        cohort = tmp_path / str(length)
        cohort.mkdir()
        with gzip.open(cohort / "records.jsonl.gz", "wt", encoding="utf-8") as output:
            for index in range(count):
                row = {**_example(length, (3, 5)), "trajectory_id": f"{length}-{index}"}
                output.write(json.dumps(row) + "\n")
    training, holdout = supervised_panel(tmp_path, [32], 2, 2, cohort_dirs=True, holdout_length=16)
    assert set(training) == {32}
    assert [row["trajectory_id"] for row in training[32]] == [f"32-{i}" for i in range(4)]
    assert [row["trajectory_id"] for row in holdout] == ["16-4", "16-5"]

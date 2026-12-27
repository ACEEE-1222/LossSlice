"""Check hybrid WORLD and expert-DP sharding against the original DP policy."""

import gzip
import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lossslice.config import Experiment
from lossslice.models.loader import load_sharded_checkpoint
from lossslice.tests.test_real_models_cpu import tiny
from lossslice.trainers.benchmark_data import frozen_panel
from lossslice.trainers.moe_learner import Strategy, score_frozen, train_step
from lossslice.trainers.runtime import Packed, Parallel


def example(replica: int) -> dict:
    count = 29 + replica * 7
    slots = (2, 5, 9, 15, 19, count - 2)
    ids = [(i + replica * 11) % 71 for i in range(count)]
    return {
        "input_ids": ids,
        "labels": [token if i in slots else -100 for i, token in enumerate(ids)],
    }


def run_step(cfg, family, batch, replica, world, *, hybrid):
    parallel = Parallel.setup(cfg)
    policy, elements = load_sharded_checkpoint(
        cfg,
        family,
        parallel,
        dtype=torch.float32,
        mlp_tile_rows=8 if hybrid and world == 8 else 0,
        decoder_checkpoint_layers=2 if hybrid and world == 8 else 1,
        non_expert_world_shard=hybrid,
    )
    for name, param in policy.named_parameters():
        size = parallel.dp_world if name in parallel.expert_parameters or not hybrid else world
        assert param.device_mesh.size() == size, name
    strategy = Strategy("exact", True)
    fixed = None
    if world == 8:
        signs = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]) * (-1 if replica else 1)
        policy.eval()
        fixed = score_frozen(policy, batch, parallel, strategy, signs)
        policy.train()
    optimizer = torch.optim.SGD(policy.parameters(), lr=1e-3)
    result = train_step(policy, batch, parallel, optimizer, strategy, frozen=fixed)
    gradients = {}
    for name, param in policy.named_parameters():
        assert param.grad is not None, name
        gradients[name] = param.grad.full_tensor().detach().clone()
    return elements, result, gradients


def _worker(rank: int, world: int, workdir: str) -> None:
    root = Path(workdir)
    cp = world // 2
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world,
        init_method=(root / "pg").as_uri(),
        timeout=timedelta(seconds=100),
    )
    try:
        family = "hysparse2" if world == 4 else "deepseek_v41"
        cfg = Experiment(
            "sft" if world == 4 else "grpo",
            "glm4_moe",
            str(root / "checkpoint"),
            "",
            "",
            [family],
            ["full"],
            ["exact"],
            1,
            cp=cp,
            ep=cp,
            fsdp=True,
            parallel_hook="lossslice.ops.experts:shard_experts",
            activation_checkpointing=world == 8,
        )
        replica = rank // cp
        batch = Packed.build([example(replica)], "cpu")
        old_elements, old_metrics, old = run_step(cfg, family, batch, replica, world, hybrid=False)
        new_elements, new_metrics, new = run_step(cfg, family, batch, replica, world, hybrid=True)
        assert new_elements <= old_elements, (rank, new_elements, old_elements)
        assert abs(new_metrics["train_loss"] - old_metrics["train_loss"]) < 1e-5
        assert abs(new_metrics["grad_norm"] - old_metrics["grad_norm"]) < 1e-5
        for expert in (False, True):
            names = [name for name in old if (".mlp.experts." in name) == expert]
            reference = torch.cat([old[name].flatten() for name in names])
            candidate = torch.cat([new[name].flatten() for name in names])
            relative = (candidate - reference).norm() / reference.norm()
            assert relative.item() < 1e-5, (rank, expert, relative.item())
            if rank == 0:
                print(f"world={world} expert={expert} rel_l2={relative.item():.9g}", flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [4, 8])
def test_world_non_experts_matches_dp_gradient_scaling(tmp_path: Path, world: int) -> None:
    torch.manual_seed(1902)
    tiny("glm", "hysparse2").model.save_pretrained(tmp_path / "checkpoint", max_shard_size="12KB")
    mp.spawn(_worker, args=(world, str(tmp_path)), nprocs=world, join=True)


def test_frozen_outcome_pairs_across_three_dp_replicas(tmp_path: Path) -> None:
    panel = tmp_path / "32768"
    panel.mkdir()
    with gzip.open(panel / "records.jsonl.gz", "wt") as output:
        for pair in range(4):
            for reward in range(2):
                output.write(
                    json.dumps({"frozen_prompt_id": str(pair), "environment_reward": reward})
                )
                output.write("\n")
    three = frozen_panel(tmp_path, 32768, 3)
    assert [[row["environment_reward"] for row in pair] for pair in three] == [[0, 1]] * 3
    assert [[row["frozen_prompt_id"] for row in pair] for pair in three] == [
        ["0", "0"],
        ["1", "1"],
        ["2", "2"],
    ]
    assert frozen_panel(tmp_path, 32768, 2) == [[three[0][0]], [three[0][1]]]

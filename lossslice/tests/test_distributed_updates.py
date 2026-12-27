"""Match FSDP2 × Ulysses/EP learner updates to a single CPU reference."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lossslice.trainers.runtime import Parallel
from lossslice.trainers.sft import run_sft

from .test_trainers_and_eval import experiment, factory, samples


def _worker(rank: int, path: str):
    import os

    os.environ.update(WORLD_SIZE="4", RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=4,
        init_method=(Path(path) / "pg").as_uri(),
        timeout=timedelta(seconds=60),
    )
    torch.set_num_threads(1)
    try:
        cfg = experiment(
            Path(path),
            model="glm4_moe",
            fsdp=True,
            cp=2,
            ep=2,
            grad_clip=0.03,
            activation_checkpointing=True,
            parallel_hook="lossslice.ops.experts:shard_experts",
        )
        expected, losses, norms = torch.load(Path(path) / "gold.pt", weights_only=True)
        original = Parallel.reduce_gradients
        calls = []
        errors = []

        def inspect(parallel, model):
            with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as collect:
                original(parallel, model)
            calls.append(
                [
                    sum(not c.kwargs.get("async_op", False) for c in collect.call_args_list),
                    sum(c.kwargs.get("async_op", False) for c in collect.call_args_list),
                ]
            )
            gold = expected[len(errors)]
            error = 0.0
            for name, p in model.named_parameters():
                if p.grad is None:
                    assert name not in gold or not torch.count_nonzero(gold[name])
                    continue
                grad = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
                target = gold[name]
                if name in parallel.expert_parameters:
                    target = target.chunk(2)[parallel.cp_rank]
                error = max(error, (grad - target).abs().max().item())
            errors.append(error)

        with patch.object(Parallel, "reduce_gradients", inspect):
            logs = run_sft(cfg, factory, samples())
        peak_grad = torch.tensor(max(errors))
        dist.all_reduce(peak_grad, op=dist.ReduceOp.MAX)
        err_loss = max(abs(r["loss"] - target) for r, target in zip(logs, losses, strict=True))
        err_norm = max(abs(r["grad_norm"] - target) for r, target in zip(logs, norms, strict=True))
        print(
            "combined rank",
            rank,
            "gradient",
            peak_grad.item(),
            "loss",
            err_loss,
            "global_norm",
            err_norm,
            "sync_calls",
            calls,
            flush=True,
        )
        assert all(mask == 1 and async_count > 1 for mask, async_count in calls)
        assert peak_grad.item() < 1e-6 and err_loss < 1e-6 and err_norm < 1e-6
        assert all(r["grad_norm"] > cfg.grad_clip for r in logs)
        assert not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


def test_two_sharded_clipped_updates_match_global_batch(tmp_path):
    captured = []

    def inspect(parallel, model):
        captured.append(
            {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        )

    cfg = experiment(tmp_path, model="glm4_moe", group_size=2, grad_clip=0.03)
    with patch.object(Parallel, "reduce_gradients", inspect):
        logs = run_sft(cfg, factory, samples())
    torch.save(
        (captured, [r["loss"] for r in logs], [r["grad_norm"] for r in logs]), tmp_path / "gold.pt"
    )
    mp.spawn(_worker, args=(str(tmp_path),), nprocs=4, join=True)

"""Multi-rank gradient parity for context and expert parallelism."""

from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lossslice.planner.layout import balanced, by_owner

from .test_real_models_cpu import tiny


def _cp_worker(rank: int, path: str):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=path, timeout=timedelta(seconds=40)
    )
    try:
        for family in ("hysparse2", "deepseek_v41"):
            torch.manual_seed(206)
            model = tiny("dense", family)
            ids = torch.arange(29) % 71
            rows = (2, 5, 7)  # original owner leaves one rank empty throughout
            offsets = (0, 11, 29)
            weights = torch.randn(3, 71) / 8
            dense = model(ids, offsets, rows, mode="full")
            (dense * weights).sum().backward()
            gold = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            for balance in (False, True):
                model.zero_grad(set_to_none=True)
                logits = model(
                    ids,
                    offsets,
                    rows,
                    cp_world=2,
                    cp_rank=rank,
                    cp_group=dist.group.WORLD,
                    balance=balance,
                )
                own = balanced(rows, 2) if balance else by_owner(rows, 15, 2)
                index = [rows.index(row) for row in own.parts[rank]]
                torch.testing.assert_close(logits, dense[index], rtol=0, atol=2e-6)
                (logits * weights[index]).sum().backward()
                worst_grad = 0.0
                for n, p in model.named_parameters():
                    if n in gold:
                        g = torch.zeros_like(p) if p.grad is None else p.grad
                        dist.all_reduce(g)
                        worst_grad = max(worst_grad, float((g - gold[n]).abs().max()))
                        torch.testing.assert_close(
                            g, gold[n], atol=8e-6, rtol=0, msg=lambda e, n=n: f"{n}: {e}"
                        )
                    else:
                        assert p.grad is None
                diff = (logits.detach() - dense.detach()[index]).abs()
                peak = diff.max() if diff.numel() else torch.tensor(0.0)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if rank == 0:
                    print(
                        "CP parity",
                        family,
                        "balanced" if balance else "owner",
                        "logits",
                        peak.item(),
                        "gradient",
                        worst_grad,
                    )
        assert not torch.cuda.is_initialized()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def test_cp_native_logits_and_gradients(tmp_path):
    mp.spawn(_cp_worker, args=((tmp_path / "cp").as_uri(),), nprocs=2, join=True)


def _ep_worker(rank: int, path: str):
    from types import SimpleNamespace

    from lossslice.ops.experts import shard_experts
    from lossslice.trainers.runtime import Parallel

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=path, timeout=timedelta(seconds=35)
    )
    try:
        torch.manual_seed(39)
        net = tiny("glm", "hysparse2")
        ids = torch.arange(27)
        offsets, targets = (0, 27), (1, 5, 21, 25)
        expected = net(ids, offsets, targets)
        expected.sum().backward()
        grads = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
        net.zero_grad(set_to_none=True)
        parallel = Parallel(rank, 2, dist.group.WORLD)
        shard_experts(net, SimpleNamespace(ep=2), parallel)
        parallel.expert_parameters = {n for n, _ in net.named_parameters() if ".mlp.experts." in n}
        result = net(ids, offsets, targets, cp_world=2, cp_group=dist.group.WORLD, cp_rank=rank)
        torch.testing.assert_close(result, expected[rank * 2 : rank * 2 + 2], atol=1e-6, rtol=0)
        result.sum().backward()
        parallel.reduce_gradients(net)
        for name, p in net.named_parameters():
            if name in grads:
                gold = (
                    grads[name].chunk(2)[rank]
                    if name in parallel.expert_parameters
                    else grads[name]
                )
                actual = torch.zeros_like(p) if p.grad is None else p.grad
                torch.testing.assert_close(actual, gold, rtol=0, atol=9e-6)
    finally:
        dist.destroy_process_group()


def test_glm_expert_hook_routes_and_returns_gradients(tmp_path):
    mp.spawn(_ep_worker, args=((tmp_path / "ep").as_uri(),), nprocs=2, join=True)

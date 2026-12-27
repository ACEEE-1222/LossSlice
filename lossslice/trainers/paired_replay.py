"""Paired replay benchmarks with one count per physical expert or replicated weight."""

import gc
from time import perf_counter

import torch
import torch.distributed as dist

from ..models.depth import inactive_readers
from ..ops.gradient_reduce import local_tensor
from ..planner.dependency import reader_plan
from ..planner.layout import balanced, by_owner
from .moe_learner import Strategy, train_step
from .optimizer import CompactAdamW
from .telemetry import append_jsonl

SEED = 20261205
REPLAY = {"Exact": Strategy("exact", True)}
REPLAY.update({f"B{b}": Strategy("replay", True, b) for b in (0, 16, 32, 64, 128, 256, 512)})
TIMING = {"Full": Strategy("full"), "TightSpan": Strategy("tight_span", True), **REPLAY}
TIMING.update({f"Flat{b}": Strategy("flat", True, b) for b in (128, 256, 512)})
TIMING["FlatInf"] = Strategy("flat", True)


def layer_rows(batch, radii, strategy, cp=8):
    """Return per-layer execution counts and imbalance measured in rows per rank."""
    n = len(batch.ids)
    width = (n + cp - 1) // cp
    plan = reader_plan(
        batch.targets, batch.offsets, radii, mode=strategy.mode, replay_radius=strategy.radius
    )
    before, after, queried = [], [], []
    cache = {}
    for part in plan.rows[1:]:
        if part not in cache:
            owner = by_owner(part, width, cp).counts
            groups = balanced(part, cp).counts if strategy.balance else owner
            cache[part] = max(owner) * cp / len(part), max(groups) * cp / len(part)
        b, a = cache[part]
        before.append(b)
        after.append(a)
        queried.append(len(part))
    return dict(
        entry_fraction=len(plan.rows[0]) / n,
        entry_rows=len(plan.rows[0]),
        layer_rows=queried,
        cp_by_owner=before,
        cp_executed=after,
        radius_sum=sum(radii),
        active_tokens=len(batch.targets),
    )


@torch.no_grad()
def restore(model, initial, lr):
    model.zero_grad(set_to_none=True)
    for name, p in model.named_parameters():
        local_tensor(p).copy_(initial[name])
    torch.manual_seed(SEED)
    model.train()
    gc.collect()
    torch.cuda.empty_cache()
    return CompactAdamW(model.parameters(), lr=lr)


@torch.no_grad()
def disjoint_grad(model, mesh):
    if mesh.full_shard_mesh is not None or mesh.dp_world != 1:
        raise ValueError("this audit assumes DP1 and DP-sharded expert weights")
    excluded = {"adapter." + n for n in inactive_readers(model.adapter)}
    result = {}
    expected = set()
    for name, p in model.named_parameters():
        if name in excluded:
            if p.grad is not None and local_tensor(p.grad).count_nonzero().item():
                raise ValueError("unexpected gradient on unused reader KV")
            continue
        expected.add(name)
        if p.grad is None:
            raise ValueError(f"missing gradient at {name}")
        if mesh.cp_rank == 0 or name in mesh.expert_parameters:
            result[name] = local_tensor(p.grad).detach()
    return result, len(expected), len(excluded)


@torch.no_grad()
def gradient_error(current, reference):
    if current.keys() != reference.keys():
        raise RuntimeError("mismatched gradient coverage")
    sums = torch.zeros(4, dtype=torch.float64, device="cuda")
    for name, grad in current.items():
        ref = reference[name].view(-1)
        for i, piece in enumerate(grad.reshape(-1).split(2**22)):
            start = i * 2**22
            b = ref[start : start + piece.numel()].to(grad.device)
            a = piece.float()
            b = b.float()
            diff = a - b
            sums += torch.stack((diff.dot(diff), b.dot(b), a.dot(a), a.dot(b))).double()
    dist.all_reduce(sums)
    error, base, norm, dot = sums.tolist()
    return dict(
        rel_l2_grad_diff=(error / base) ** 0.5,
        grad_cosine=dot / (base * norm) ** 0.5,
        full_norm=base**0.5,
        grad_norm=norm**0.5,
    )


def parity(model, mesh, batch, arms, path):
    """Compare gradients at identical initial weights before any optimizer steps."""
    ref = None
    for name in ["Full", "full_repeat", *[arm for arm in arms if arm != "Full"]]:
        torch.manual_seed(SEED)
        model.zero_grad(set_to_none=True)
        strategy = TIMING["Full" if name == "full_repeat" else name]
        loss = -strategy.evaluate(model, batch, mesh).sum() / len(batch.targets)
        loss.backward()
        mesh.reduce_gradients(model)
        value = mesh.mean_metrics(loss).item()
        here, checked, bypass = disjoint_grad(model, mesh)
        counts = torch.tensor(sum(v.numel() for v in here.values()), device="cuda")
        dist.all_reduce(counts)
        if ref is None:
            ref = {key: val.contiguous().cpu() for key, val in here.items()}
            base = value
            metrics = {}
        else:
            metrics = gradient_error(here, ref)
        if mesh.cp_rank == 0:
            row = dict(
                arm=name,
                loss=value,
                abs_loss_diff=abs(value - base),
                **metrics,
                missing_gradients=0,
                tensors_checked=checked,
                elements=counts.item(),
                unused_readonly_projections=bypass,
            )
            append_jsonl(path, row)
            print("audit", name, value, row.get("rel_l2_grad_diff"), flush=True)
        del here, loss
    model.zero_grad(set_to_none=True)


def update_group(model, mesh, initial, lr, cases, batches, out):
    for arm in cases:
        opt = restore(model, initial, lr)
        strategy = TIMING[arm]
        wall, start = 0.0, perf_counter()
        for i, batch in enumerate(batches):
            dist.barrier()
            stats = train_step(model, batch, mesh, opt, strategy)
            wall += stats["t_step_total_s"]
            phases = [k for k in stats if k.startswith(("t_producer", "t_consumer"))]
            slow = torch.tensor([stats[k] for k in phases], dtype=torch.float64, device="cuda")
            dist.all_reduce(slow, op=dist.ReduceOp.MAX)
            if mesh.cp_rank == 0:
                stats.update(layer_rows(batch, model.adapter.radii, strategy, mesh.cp_world))
                stats["max_phase_s"] = dict(zip(phases, slow.tolist(), strict=True))
                row = dict(
                    arm=arm,
                    step=i,
                    warmup=i < 2,
                    time_in_updates_s=wall,
                    total_wall_s=perf_counter() - start,
                    **stats,
                )
                append_jsonl(out / "steps.jsonl", row)
                print(
                    out.name,
                    arm,
                    i,
                    stats["t_step_total_s"],
                    stats["peak_alloc_gib"],
                    stats["alloc_retries"],
                    flush=True,
                )
        del opt

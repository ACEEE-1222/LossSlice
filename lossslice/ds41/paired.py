"""Counterbalanced timings. Only one arm's parameters and moments occupy HBM."""

import torch

from .inputs import records


def order(modes, i):
    n = len(modes)
    base = [0]
    for j in range(1, n):
        base.append((j + 1) // 2 if j % 2 else n - j // 2)
    if n % 2 and i // n % 2:
        base = base[::-1]
    return [modes[(k + i) % n] for k in base]


@torch.no_grad()
def stash(params, opt):
    """Snapshot the adapter and optimizer between timed updates."""
    states = [opt.state[p] for p in params]
    tensors = [*params, *(s["exp_avg"] for s in states), *(s["exp_avg_sq"] for s in states)]
    step = torch.stack([s["step"] for s in states]).cpu()
    return torch.cat([p.view(-1) for p in tensors]).cpu(), step


@torch.no_grad()
def recover(params, args, state, start):
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True, weight_decay=0)
    if state is None:
        for p, x in zip(params, start, strict=True):
            p.copy_(x, non_blocking=True)
    else:
        packed, step = state
        n = len(params)
        flat = packed.to(params[0].device)
        chunks = flat.split([p.numel() for p in params] * 3)
        steps = step.to(params[0].device).unbind()
        for i, p in enumerate(params):
            p.copy_(chunks[i].view_as(p))
            opt.state[p] = dict(
                step=steps[i],
                exp_avg=chunks[n + i].view_as(p).clone(),
                exp_avg_sq=chunks[2 * n + i].view_as(p).clone(),
            )
    return opt


def alternate(model, groups, out, length, args, start, update, finish):
    params = [p for p in model.parameters() if p.requires_grad]
    states = dict.fromkeys(args.modes)
    assert len(states) == len(args.modes)
    size = torch.distributed.get_world_size() // args.cp * args.accumulate
    n_batches = len(records(length)) // size
    count = args.steps + args.warmup
    cycle = args.cycle or count
    assert 0 < cycle <= n_batches - args.offset - args.validate
    from .runtime import report

    report(phase="alternating", length=length, n_batches=n_batches, cycle=cycle)
    torch.cuda.empty_cache()
    for i in range(count):
        names = order(args.modes, i - args.warmup)
        for mode in names:
            opt = recover(params, args, states[mode], start)
            update(model, mode, length, args, groups, out, opt, i, args.offset + i % cycle)
            model.zero_grad(set_to_none=True)
            if i + 1 < count:
                states[mode] = stash(params, opt)
            else:
                finish(model, mode, length, args, groups[0], out)
            del opt

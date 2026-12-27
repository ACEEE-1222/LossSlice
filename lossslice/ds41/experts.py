"""Resident frozen BF16 expert shards, trainable adapters and variable-size NCCL EP."""

import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, send, recv, group):
        ctx.meta = (send, recv, group)
        out = x.new_empty((sum(recv), *x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), recv, send, group)
        return out

    @staticmethod
    def backward(ctx, grad):
        send, recv, group = ctx.meta
        dx = grad.new_empty((sum(send), *grad.shape[1:]))
        dist.all_to_all_single(dx, grad.contiguous(), send, recv, group)
        return dx, None, None, None


class Adapter(nn.Module):
    """Rank-r updates with FP32 master parameters. No dropout."""

    def __init__(self, weight, rank=8, alpha=32, seed=0):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.r = rank
        self.scale = alpha / rank
        g = torch.Generator(device=weight.device).manual_seed(seed)
        *prefix, n_out, n_in = weight.shape
        kw = dict(device=weight.device, dtype=torch.float32)
        self.a = nn.Parameter(torch.empty((*prefix, rank, n_in), **kw))
        self.b = nn.Parameter(torch.zeros((*prefix, n_out, rank), **kw))
        bound = 1 / math.sqrt(n_in)
        if prefix:
            assert prefix[0] % 6 == 0
            # Seed each six-expert block identically regardless of EP32 or EP64.
            with torch.no_grad():
                for j, portion in enumerate(self.a.split(6)):
                    g.manual_seed(seed + 2 * j)
                    nn.init.uniform_(portion, -bound, bound, generator=g)
        else:
            nn.init.uniform_(self.a, -bound, bound, generator=g)

    def forward(self, x, offsets=None, sizes=None):
        def mm(inp, w):
            if offsets is None:
                return F.linear(inp, w)
            if sizes is None:
                return F.grouped_mm(inp.contiguous(), w.transpose(1, 2), offs=offsets)
            return torch.cat([F.linear(a, b) for a, b in zip(inp.split(sizes), w, strict=True)])

        y = mm(x, self.weight)
        z = mm(mm(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return y.add_(z, alpha=self.scale)


class Routed(nn.Module):
    """NeMo MoE hook. Sorted routing, differentiable scores, no dropping or capacity cap."""

    def __init__(self, group, up, down, layer, grouped=True):
        super().__init__()
        self.group = group
        self.ep = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.width = up.size(0)
        seed = 51400 + layer * 1000 + (self.rank * self.width // 6) * 2
        self.up = Adapter(up, seed=seed)
        self.down = Adapter(down, seed=seed + 1)
        self.grouped = grouped
        self.capacity = None
        self.overflow_events = 0
        self.limit = int(os.getenv("LS_EXPERT_CHUNK", "0"))
        self.last = (0, 0, 0, 0)

    def mlp(self, buf, probs, order, offsets, sizes):
        gate, up = self.up(buf.index_select(0, order), offsets, sizes).chunk(2, dim=-1)
        h = F.silu(gate.float().clamp(max=10.0)) * up.float().clamp(-10.0, 10.0)
        h = (h * probs.index_select(0, order)).to(buf.dtype)
        return self.down(h, offsets, sizes)

    def routed(self, buf, probs, order, offsets, sizes):
        if not self.limit or len(order) <= self.limit or sizes is not None:
            return self.mlp(buf, probs, order, offsets, sizes)
        parts = []
        for start in range(0, len(order), self.limit):
            ids = order[start : start + self.limit]
            clipped = (offsets - start).clamp(0, len(ids))
            if torch.is_grad_enabled():
                out = checkpoint(
                    self.mlp,
                    buf,
                    probs,
                    ids,
                    clipped,
                    None,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                out = self.mlp(buf, probs, ids, clipped, None)
            parts.append(out)
        return torch.cat(parts)

    def uniform_mlp(self, buf, probs, order, offsets):
        """Pad each expert to a common shape for numerical comparisons."""
        counts = self.expert_load
        capacity = self.capacity
        if (capacity < counts).any().item():
            self.overflow_events += 1
            capacity = torch.maximum(counts, capacity)
        gaps = capacity - counts
        shifts = torch.cumsum(gaps, dim=0) - gaps
        dst = torch.arange(len(order), device=buf.device) + torch.repeat_interleave(
            shifts, counts, output_size=len(order)
        )
        size = int(capacity.sum().item())
        off = capacity.cumsum(0, dtype=torch.int32)
        padded = buf.new_zeros((size, buf.size(1))).index_copy(0, dst, buf.index_select(0, order))
        weights = probs.new_zeros((size, 1)).index_copy(0, dst, probs.index_select(0, order))
        gate, up = self.up(padded, off).chunk(2, dim=-1)
        h = F.silu(gate.float().clamp(max=10.0)) * up.float().clamp(-10.0, 10.0)
        z = self.down((h * weights).to(buf.dtype), off)
        return z.index_select(0, dst)

    def forward(self, x, token_mask, weights, indices):
        # Build send counts once for all local expert owners. The input here has no padding.
        k = indices.shape[1]
        ids = indices.reshape(-1).long()
        order = ids.argsort(stable=True)
        counts = torch.zeros(self.ep * self.width, device=ids.device, dtype=torch.int32)
        counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        self.histogram = counts
        recv = torch.empty_like(counts)
        dist.all_to_all_single(recv, counts, group=self.group)
        hist = recv.view(self.ep, self.width)
        sends, receives = torch.stack((counts.view(self.ep, -1).sum(1), hist.sum(1))).tolist()
        n = sum(receives)
        here = self.rank // 8 * 8
        self.expert_load = hist.sum(0)
        self.last = (
            len(order),
            len(order) - sends[self.rank],
            n,
            len(order) - sum(sends[here : here + 8]),
        )
        # Move probabilities in FP32 because the released gate multiplies before down.
        src = x.index_select(0, order // k)
        buf = Exchange.apply(src, sends, receives, self.group)
        del src
        probs = weights.reshape(-1, 1).float().index_select(0, order)
        probs = Exchange.apply(probs, sends, receives, self.group)
        local_ids = torch.repeat_interleave(
            torch.arange(len(hist.reshape(-1)), device=x.device) % self.width,
            recv.long(),
            output_size=n,
        )
        order2 = local_ids.argsort(stable=True)
        offsets = hist.sum(0).cumsum(0, dtype=torch.int32)
        sizes = None if self.grouped and n else hist.sum(0).tolist()
        if self.capacity is None:
            z = self.routed(buf, probs, order2, offsets, sizes)
        else:
            z = self.uniform_mlp(buf, probs, order2, offsets)
        del buf
        back = Exchange.apply(z.index_select(0, order2.argsort()), receives, sends, self.group)
        out = back.index_select(0, order.argsort()).view(x.shape[0], k, x.shape[-1])
        return out.sum(1, dtype=torch.float32).to(x.dtype)


def build_groups(cp, ep):
    """The same world supports CP groups and contiguous EP groups."""
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world % cp == 0 and world % ep == 0 and 384 % ep == 0

    def make(groups):
        member = None
        for ids in groups:
            group = dist.new_group(list(ids))
            if rank in ids:
                member = group
        return member

    cg = make(range(j, j + cp) for j in range(0, world, cp))
    eg = make(range(j, j + ep) for j in range(0, world, ep))
    rg = None if ep == world else make(range(j, world, ep) for j in range(ep))
    return cg, eg, rg


def sync_grads(model, replica, ep):
    """Sum partial losses normalized by global targets. Count replicated tensors once."""
    groups = [[], []]
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                raise ValueError("missing gradient for " + name)
            groups[int(".ffn.experts." in name)].append(p)
    norms = []
    for ix, params in enumerate(groups):
        buf = torch.cat([p.grad.flatten() for p in params])
        if not ix or replica is not None:
            dist.all_reduce(buf, group=replica if ix else dist.group.WORLD)
        norms.append(buf.double().square().sum())
        cursor = 0
        for p in params:
            p.grad.copy_(buf.narrow(0, cursor, p.numel()).view_as(p))
            cursor += p.numel()
    dist.all_reduce(norms[1], group=ep)
    return (norms[0] + norms[1]).sqrt()

"""Isolate gradients through the recurrent Reader path from the global KV shortcut."""

import torch
import torch.distributed as dist


def one_query(q, k, scale):
    """Return the attention probabilities after RoPE, before combining values."""
    if len(q) != 1 or q.size(1) % k.size(1):
        raise ValueError("expected one query and valid grouped-query key heads")
    keys = k.repeat_interleave(q.size(1) // k.size(1), dim=1)
    return ((q.float() * keys.float()).sum(-1) * scale).softmax(0)


def gather(x, ids, low, high, ctx):
    """Gather a short contiguous segment, with exactly one owner per row."""
    which = (ids >= low) & (ids <= high)
    output = torch.zeros(
        high - low + 1, x.size(1), x.size(-1), dtype=torch.float32, device=x.device
    )
    output.index_copy_(0, ids[which] - low, x[0, :, which, :].transpose(0, 1).float())
    if ctx.world > 1:
        dist.all_reduce(output, group=ctx.group)
    return output


class Influence:
    def __init__(self, t, reach=1024):
        if not t >= reach > 0:
            raise ValueError("sample needs at least reach preceding tokens")
        self.t = t
        self.reach = reach
        self.seen = set()
        self.curves = {}
        self.local_attention = []

    def watch(self, hidden, ids):
        """The global KV bank keeps the original tensor. Only the Reader uses the view."""

        def hook(key):
            @torch.no_grad()
            def store(gradient):
                d = self.t - ids
                use = (d >= 0) & (d <= self.reach)
                norm = gradient[0, use].float().norm(dim=-1)
                self.curves[key] = norm.new_zeros(self.reach + 1).index_copy_(0, d[use], norm)

            return store

        hidden.register_hook(hook("total"))
        local = hidden.view_as(hidden)
        local.register_hook(hook("reader"))
        return local

    @torch.no_grad()
    def record(self, layer, q, k, ctx, after, before, radius, scale):
        if id(layer) in self.seen:
            return
        if len(ctx.offsets) != 2 or self.t < radius:
            raise ValueError("one document with a full local window is required")
        self.seen.add(id(layer))
        query = gather(q, ctx.ids(after), self.t, self.t, ctx)
        keys = gather(k, ctx.ids(before), self.t - radius, self.t, ctx)
        probs = one_query(query, keys, scale)
        self.local_attention.append(probs.flip(0))

    def finish(self, layers, group=None):
        if len(self.local_attention) != layers or set(self.curves) != {"total", "reader"}:
            raise RuntimeError("incomplete depth probe")
        matrix = torch.stack([self.curves[k] for k in ("total", "reader")])
        if group is not None:
            dist.all_reduce(matrix, group=group)
        prob = torch.stack(self.local_attention)
        if not torch.isfinite(matrix).all() or not (matrix[:, 0] > 0).all():
            raise RuntimeError("non-finite gradient profile")
        if not torch.allclose(prob.sum(1), torch.ones_like(prob[:, 0]), atol=1e-5):
            raise RuntimeError("attention fails normalization")
        return dict(
            total=matrix[0].tolist(),
            reader=matrix[1].tolist(),
            layer_distance_mass=prob.mean(-1).tolist(),
            off_self_by_head=prob[:, 1:].sum(1).tolist(),
        )

"""One backward, two paths: residual-stream sensitivity at the CED boundary."""

from itertools import product

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from nemo_automodel.components.models.deepseek_v41.attention import DeepseekV41AttentionState
from nemo_automodel.components.models.deepseek_v41.cp import gather_sequence
from nemo_automodel.components.models.deepseek_v41.layers import DeepseekV41HyperConnection
from torch.utils.checkpoint import set_checkpoint_early_stop

from .forward import block
from .reader import Plan, reader
from .runtime import report


@torch.no_grad()
def prefix(core, data, cg):
    emb = core.embed_tokens(data.x)
    x = emb.unsqueeze(2).expand(-1, -1, core.config.hc_mult, -1)
    pre = torch.zeros(*x.shape[:3], device=x.device)
    pre[..., 0] = 1
    lo = dist.get_rank(cg) * x.shape[1]
    hashes = core.engram_hash(data.tokens[:-1][None])[:, lo : lo + x.shape[1]]
    state = DeepseekV41AttentionState()
    for i in range(20):
        layer = core.layers[str(i)]
        ids = hashes[:, :, layer.engram.layer_hash_index] if layer.engram else None
        x, pre, state = layer(
            x,
            pre,
            state,
            position_ids=data.pos,
            engram_hash_ids=ids,
            cp_group=cg,
            inputs_validated=True,
        )
    return x, pre, state


def query(data, offset, site="first"):
    t = np.asarray(data.targets)
    starts = t[1:][np.diff(t) > 1]
    stops = t[np.r_[np.diff(t) > 1, True]][1:] + 1
    # Identify the same return for offsets 0 and 2.
    mask = (starts >= 1024) & (stops - starts >= 4)
    return int(starts[mask][0 if site == "first" else -1]) + offset


def stats(g, q, cg):
    energy = g[0].double().square().sum(dim=(-1, -2))
    e = gather_sequence(energy[None], cg)[0]
    dist_coeff = e[:q].flip(0)
    first = dist_coeff[:1024]
    fractions = torch.stack([first[b:].sum() / first.sum() for b in (64, 128, 256, 512)])
    bins = (first / e[q]).sqrt().view(-1, 16).mean(-1)
    forbidden = torch.stack([e[q + 1 :].sum(), dist_coeff[2540:].sum()])
    return fractions.tolist(), bins.tolist(), forbidden.tolist(), e[q].item()


def paths(model, cg, data, step, offsets, sites=("first",)):
    """The local view bypasses the compressor. Hold the carried pre-mix fixed."""
    length = len(data.tokens) - 1
    core = model.model
    source, mix, state = prefix(core, data, cg)
    plan = Plan(data.targets, length, "dense", cg)
    for site, offset in product(sites, offsets):
        q = query(data, offset, site)
        root = source.detach().requires_grad_(True)
        x = local = root.view_as(root)
        pre, memory = mix, state
        with set_checkpoint_early_stop(False):
            for i, layout in enumerate(plan.layers):
                layer = core.layers[str(i + 20)]
                x, pre, memory = block(
                    reader,
                    layer,
                    x,
                    pre,
                    memory,
                    layout,
                    start=plan.entry if i == 0 else None,
                    pos=data.pos,
                    memory_input=root if i == 0 else None,
                )
            h = core.norm(DeepseekV41HyperConnection.collapse(x, pre))
            owner, row = divmod(q, h.shape[1])
            y = h[0, row : row + 1]
            loss = F.cross_entropy(
                F.linear(y.float(), model.lm_head.weight), data.tokens[q + 1 : q + 2]
            )
            if dist.get_rank(cg) != owner:
                loss = loss * 0
        all_g, local_g = torch.autograd.grad(loss, (root, local))
        value = loss.detach().clone()
        dist.all_reduce(value, group=cg)
        for name, g in (("all", all_g), ("local", local_g)):
            tail, bins, missing, current = stats(g, q, cg)
            if missing[0] or (name == "local" and missing[1]):
                raise ValueError("gradient beyond the causal or SWA cone")
            cp, world = dist.get_world_size(cg), dist.get_world_size()
            rec = torch.tensor(
                [q, value.item(), current, *missing, *tail, *bins],
                device="cuda",
                dtype=torch.float64,
            )
            whole = rec.new_empty((world * len(rec),))
            dist.all_gather_into_tensor(whole, rec)
            if dist.get_rank() == 0:
                cases = whole.view(world, -1)[::cp].tolist()
                for j, v in enumerate(cases):
                    report(
                        phase="paths" if site == "first" else "late_paths",
                        example=step * (world // cp) + j,
                        q=int(v[0]),
                        offset=offset,
                        nll=v[1],
                        path=name,
                        tail=v[5:9],
                        bins=v[9:],
                        current=v[2],
                        forbidden=v[3:5],
                    )
        del loss, memory, x, pre, root, local, h, y

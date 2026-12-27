"""Identical causal tokens, optimizer, activation checkpoint policy and loss head."""

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from nemo_automodel.components.models.deepseek_v41.attention import DeepseekV41AttentionState
from nemo_automodel.components.models.deepseek_v41.layers import DeepseekV41HyperConnection
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from .plan import shard
from .reader import Plan, Scatter, reader, tensor


def block(fn, *args, **kwargs):
    if not torch.is_grad_enabled():
        return fn(*args, **kwargs)
    return checkpoint(fn, *args, **kwargs, use_reentrant=False, preserve_rng_state=False)


def ce(x, head, targets):
    scores = F.linear(x.float(), head)
    return F.cross_entropy(scores, targets, reduction="sum")


def gather_targets(data, group, plan, h):
    rows = plan.rows[-1] if plan is not None else np.arange(len(data.tokens) - 1)
    targets = np.asarray(data.targets)
    cp, rank = dist.get_world_size(group), dist.get_rank(group)
    ids, valid = shard(targets, cp, rank)
    keep = tensor(np.flatnonzero(valid))
    z = Scatter(rows, targets, group)(h)[0, keep]
    labels = data.tokens[tensor(ids[valid]) + 1]
    return z, labels, ids[valid]


def post_tool(data, positions):
    t = np.asarray(data.targets)
    starts = t[1:][np.diff(t) > 1]
    offsets = (
        positions
        - np.maximum(starts[np.maximum(np.searchsorted(starts, positions, side="right") - 1, 0)], 0)
        if len(starts)
        else np.full_like(positions, -1)
    )
    return tensor(np.flatnonzero((offsets >= 0) & (offsets < 4)))


def run(model, group, data, mode, *, probe=False):
    core = model.model
    length = len(data.tokens) - 1
    plan = None if mode == "full" else Plan(data.targets, length, mode, group)
    emb = core.embed_tokens(data.x)
    x = emb.unsqueeze(2).expand(-1, -1, core.config.hc_mult, -1)
    pre = torch.zeros(*x.shape[:3], dtype=torch.float32, device=x.device)
    pre[..., 0] = 1
    lo = dist.get_rank(group) * x.size(1)
    hashes = core.engram_hash(data.tokens[:-1][None])[:, lo : lo + x.size(1)]
    state = DeepseekV41AttentionState()
    with set_checkpoint_early_stop(False):
        for i, layer in enumerate(core.layers.values()):
            if i < 20 or plan is None:
                hid = hashes[:, :, layer.engram.layer_hash_index] if layer.engram else None
                x, pre, state = block(
                    layer,
                    x,
                    pre,
                    state,
                    position_ids=data.pos,
                    cp_group=group,
                    inputs_validated=True,
                    engram_hash_ids=hid,
                )
            else:
                x, pre, state = block(
                    reader,
                    layer,
                    x,
                    pre,
                    state,
                    plan.layers[i - 20],
                    start=plan.entry if i == 20 else None,
                    pos=data.pos,
                )
        h = core.norm(DeepseekV41HyperConnection.collapse(x, pre))
        y, labels, positions = gather_targets(data, group, plan, h)
        head = model.lm_head.weight
        pieces = []
        for j in range(0, len(y), 128):
            pieces.append(block(ce, y[j : j + 128], head, labels[j : j + 128]))
        nll = sum(pieces) if pieces else y.sum().float() * 0
    probs = None
    if probe:
        with torch.no_grad():
            ids = post_tool(data, positions)
            probs = F.linear(y[ids].float(), head).log_softmax(-1)
    rows = (length * 20,) * 2 if plan is None else (plan.useful, plan.physical)
    return nll / data.count, probs, rows

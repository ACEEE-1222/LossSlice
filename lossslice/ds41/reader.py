"""Compact the physical rows that execute DeepSeek-V4.1-Flash's upper twenty blocks.

A long-range lookup still follows the complete, differentiable layer-20 CSA2
representation. SWA sees original token distances, including at CP boundaries.
"""

from dataclasses import replace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from nemo_automodel.components.models.deepseek_v41.attention import (
    DeepseekV41AttentionState,
    _apply_rope,
)
from nemo_automodel.components.models.deepseek_v41.cp import gather_sequence, gather_window
from nemo_automodel.components.models.deepseek_v41.quantization import quantize_cache

from .experts import Exchange
from .plan import overlapping_ranges, segments, shard, slots, transition
from .sm120 import sparse120


def tensor(x):
    return torch.as_tensor(x, device="cuda")


class Scatter:
    def __init__(self, src, dst, group):
        self.group = group
        move = transition(src, dst, dist.get_world_size(group), dist.get_rank(group))
        self.same = move is None
        if move is not None:
            self.take, self.send, self.recv = tensor(move.take), move.send, move.recv

    def __call__(self, x):
        if self.same or x is None:
            return x
        sent = x[0].index_select(0, self.take)
        if len(self.send) == 1:
            return sent[None]
        return Exchange.apply(sent, self.send, self.recv, self.group)[None]


class BlockRows:
    def __init__(self, src, dst, group, length, halo=False):
        self.group = group
        cp, rank = dist.get_world_size(group), dist.get_rank(group)
        self.move = Scatter(src, dst, group)
        self.intervals = None
        if halo and not self.move.same:
            first, transfer = overlapping_ranges(src, dst, cp, rank)
            self.intervals = (first, tensor(transfer.take), transfer.send, transfer.recv)
        out, _ = shard(dst, cp, rank)
        self.qpos = tensor(out)[None]
        self.ipos = self.qpos if self.move.same else tensor(shard(src, cp, rank)[0])[None]
        self.idx = tensor(slots(src, out, length))[None]
        self.valid = torch.ones_like(self.qpos, dtype=torch.bool)


class Plan:
    def __init__(self, targets, length, mode, group):
        self.length = length
        self.mode = mode
        halo = mode.endswith("_halo")
        static = mode.endswith("_static")
        base = mode.removesuffix("_halo").removesuffix("_static")
        self.rows = segments(targets, length, base)
        if static:
            self.rows = (self.rows[0],) * len(self.rows)
        self.entry = Scatter(np.arange(length), self.rows[0], group)
        self.layers = []
        prev = None
        for src, dst in zip(self.rows[:-1], self.rows[1:], strict=True):
            if prev is None or src is not prev[0] or dst is not prev[1]:
                layer = BlockRows(src, dst, group, length, halo)
            self.layers.append(layer)
            prev = (src, dst)
        self.useful = sum(len(r) for r in self.rows[1:])
        cp, rank = dist.get_world_size(group), dist.get_rank(group)
        self.physical = sum((len(r) + cp - 1) // cp * cp for r in self.rows[1:])
        last, valid = shard(self.rows[-1], cp, rank)
        self.keep = tensor(np.flatnonzero(valid & np.isin(last, targets)))
        self.pos = self.layers[-1].qpos[0, self.keep]


def new_memory(layer, x, pre, pos, group):
    """All CED memory is generated before any compact local computation."""
    attn = layer.attn
    assert attn.compress_ratio == 1 and attn.compressor is not None
    inp = layer.attn_norm(layer.attn_hc.collapse(x, pre))
    latent = attn.compressor(inp)
    angles = attn.rotary_emb(pos)
    shared = quantize_cache(_apply_rope(latent, angles), format="nvfp4", block_size=16)
    shared = gather_sequence(shared, group)
    valid = torch.ones(shared.shape[:2], device=x.device, dtype=torch.bool)
    state = DeepseekV41AttentionState(
        global_valid=valid, compressed_kv=shared, compressed_valid=valid, compression_ratio=1
    )
    return state, latent, angles


def attention(attn, hidden, state, rows, latent, mem_angles):
    group = rows.group
    angles_in = attn.rotary_emb(rows.ipos)
    win = quantize_cache(
        _apply_rope(attn.kv_norm(attn.wkv(hidden)), angles_in), format="fp8", block_size=32
    )
    if rows.move.same:
        win, start = gather_window(win, group, window_size=attn.window_size)
        angles = angles_in
    else:
        if rows.intervals is None:
            win, start = gather_sequence(win, group), 0
        else:
            start, ids, send, recv = rows.intervals
            win = Exchange.apply(win[0].index_select(0, ids), send, recv, group)[None]
        hidden = rows.move(hidden)
        angles = attn.rotary_emb(rows.qpos)
        state = replace(
            state,
            topk_indices=rows.move(state.topk_indices) if attn.indexer is None else None,
            candidates=rows.move(state.candidates),
            sparse_plan=None,
        )
    qlat = attn.q_norm(attn.wq_a(hidden))
    query = _apply_rope(attn.wq_b(qlat).unflatten(-1, (attn.num_heads, attn.head_dim)), angles)
    if attn.indexer is not None:
        state = attn.indexer(
            hidden,
            query_latent=qlat,
            latent=latent,
            angles=angles,
            compressed_angles=mem_angles,
            state=state,
            position_ids=rows.qpos,
            cp_group=group,
        )
    selected = state.topk_indices
    win_slots = torch.where(rows.idx >= 0, rows.idx - start, -1)
    global_slots = torch.where(selected >= 0, selected + win.size(1), -1)
    ids = torch.cat((win_slots, global_slots.int()), dim=-1)
    ids = F.pad(ids, (0, -ids.size(-1) % 64), value=-1)
    kv = torch.cat((win, state.compressed_kv), dim=1)
    out = sparse120(query, kv, attn.sinks_param(query), ids, attn.head_dim**-0.5)
    return attn._project_output(out, angles, rows.valid), state


def reader(layer, x, pre, state, rows, *, start=None, pos=None, memory_input=None):
    if start is not None:
        source = x if memory_input is None else memory_input
        state, latent, angles = new_memory(layer, source, pre, pos, rows.group)
        x, pre = start(x), start(pre)
    else:
        assert layer.attn.compressor is None
        latent = angles = None
    hidden = layer.attn_norm(layer.attn_hc.collapse(x, pre))
    out, state = attention(layer.attn, hidden, state, rows, latent, angles)
    x = rows.move(x)
    attn_mix = layer.attn_hc(x)
    x = layer.attn_hc.expand(out, x, attn_mix)
    ffn_mix = layer.ffn_hc(x)
    hidden = layer.ffn_hc.collapse(x, attn_mix.pre)
    if hasattr(layer.ffn.gate, "set_routing_context"):
        layer.ffn.gate.set_routing_context(None, None)
    y = layer.ffn(layer.ffn_norm(hidden), None)
    return layer.ffn_hc.expand(y, x, ffn_mix), ffn_mix.pre, state

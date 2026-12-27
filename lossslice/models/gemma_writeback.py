"""Controlled Gemma adaptation with local, trainable Reader K/V projections."""

from bisect import bisect_left, bisect_right
from copy import deepcopy
from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn

from ..ops.masks import Runs, _run_attention
from ..planner.dependency import RowIds


@dataclass(frozen=True)
class Window:
    select: RowIds
    local: Runs
    shared: Runs | None


def window(before, after, offsets, radius, shared_radius=None):
    """Build bottom-right-aligned FlashAttention runs for sparse absolute keys.

    A missing key inside a short gap invalidates a shifted window on compressed
    rows. A singleton run containing just the visible keys is exact there.
    Long contiguous interiors use a single packed call with the same radius.
    """
    index = {v: i for i, v in enumerate(before)}
    select = tuple(index[v] for v in after)
    cu_q, cu_k, keys = [0], [0], []
    i = 0
    while i < len(after):
        x = after[i]
        origin = bisect_right(offsets, x) - 1
        lo = bisect_left(before, max(offsets[origin], x - radius))
        j = i + 1
        if x - before[lo] == select[i] - lo:
            while (
                j < len(after) and after[j] == after[j - 1] + 1 and after[j] < offsets[origin + 1]
            ):
                j += 1
        keys.extend(range(lo, select[j - 1] + 1))
        cu_q.append(j)
        cu_k.append(len(keys))
        i = j
    local = Runs(tuple(range(len(after))), tuple(keys), tuple(cu_q), tuple(cu_k))
    shared = (
        None
        if shared_radius is None
        else Runs.build(after, offsets, shared_radius, key_alignment=64)
    )
    return Window(select, local, shared)


def rotate_kv(attn, normed, angles):
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    shape = (*normed.shape[:-1], -1, attn.head_dim)
    k = attn.k_norm(attn.k_proj(normed).view(shape))
    k = apply_rotary_pos_emb(k, *angles, unsqueeze_dim=2)
    v = attn.v_norm(attn.v_proj(normed).view(shape))
    return k.transpose(1, 2), v.transpose(1, 2)


class LocalAttention(nn.Module):
    """Same query and output weights, copied local K/V, optional shared SWA."""

    def __init__(self, source, anchor, radius, alpha):
        super().__init__()
        self.q_proj, self.q_norm, self.o_proj = source.q_proj, source.q_norm, source.o_proj
        self.head_dim, self.scaling = source.head_dim, source.scaling
        self.radius, self.alpha = radius, alpha
        self.shared_radius = source.sliding_window - 1
        if source.head_dim != anchor.head_dim or anchor.v_proj is None:
            raise ValueError("invalid sliding anchor")
        for field in ("k_proj", "v_proj", "k_norm", "v_norm"):
            setattr(self, field, deepcopy(getattr(anchor, field)))

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        shared_kv_states,
        local_kv,
        **kwargs,
    ):
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        q = self.q_norm(self.q_proj(hidden_states).unflatten(-1, (-1, self.head_dim)))
        q = apply_rotary_pos_emb(q, *position_embeddings, unsqueeze_dim=2).transpose(1, 2)
        out = _run_attention(q, *local_kv, attention_mask.local, self.radius, self.scaling)
        if self.alpha == 0.5:
            shared = shared_kv_states["sliding_attention"]
            base = _run_attention(
                q, *shared, attention_mask.shared, self.shared_radius, self.scaling
            )
            out = (out + base) / sqrt(2)
        return self.o_proj(out.transpose(1, 2).flatten(2)), None


class LocalLayer(nn.Module):
    """Preserve the native residual, FFN and PLE. Project keys on input rows only."""

    def __init__(self, layer, anchor, radius, alpha):
        super().__init__()
        layer.self_attn = LocalAttention(layer.self_attn, anchor, radius, alpha)
        self.native = layer

    def forward(
        self,
        hidden,
        per_layer,
        *,
        shared_kv_states,
        position_ids,
        position_embeddings,
        attention_mask,
        **kwargs,
    ):
        attn = self.native.self_attn
        kv = rotate_kv(attn, self.native.input_layernorm(hidden), position_embeddings)
        keep = torch.tensor(attention_mask.select, dtype=torch.long, device=hidden.device)
        return self.native(
            hidden.index_select(1, keep),
            per_layer.index_select(1, keep) if per_layer is not None else None,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids.index_select(1, keep),
            position_embeddings=tuple(a.index_select(1, keep) for a in position_embeddings),
            attention_mask=attention_mask,
            local_kv=kv,
            **kwargs,
        )


def install(adapter, alpha, radius=127):
    if alpha not in (1.0, 0.5) or radius < 1 or any(adapter.radii):
        raise ValueError("expected an unmodified shared reader and a valid mixing setting")
    core = adapter.core
    types = core.config.layer_types
    anchor_id = max(i for i in range(adapter.boundary) if types[i] == "sliding_attention")
    anchor = core.layers[anchor_id].self_attn
    radii = []
    for i in range(adapter.boundary, len(core.layers)):
        local = types[i] == "sliding_attention"
        if local:
            core.layers[i] = LocalLayer(core.layers[i], anchor, radius, alpha)
        radii.append(radius if local else 0)
    adapter.radii = tuple(radii)
    adapter.local_alpha = alpha
    adapter.anchor_id = anchor_id
    return adapter

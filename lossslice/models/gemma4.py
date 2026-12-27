"""Native Gemma4TextModel reader slicing with original PLE, RoPE and shared KV."""

from collections import UserDict
from contextlib import nullcontext
from functools import partial

import torch
from torch import Tensor, nn

from ..ops.masks import Runs, cpu_block_attention, flex_mask, visible
from ..planner.dependency import Mode, RowIds, reader_plan
from .gemma_attention import GlobalChunks, packed_attention
from .gemma_writeback import window as writeback_window
from .recompute import run_layer, trim_layer_cuda_cache


def _cpu_packed_attention(
    module: nn.Module,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attention_mask,
    scaling: float | None = None,
    **kwargs,
):
    return cpu_block_attention(q, k, v, attention_mask, scaling).transpose(1, 2).contiguous(), None


class SoftcapHead(nn.Module):
    def __init__(self, head: nn.Linear, cap: float) -> None:
        super().__init__()
        self.projection, self.cap = head, cap
        self.in_features = head.in_features

    @property
    def weight(self) -> Tensor:
        return self.projection.weight

    def forward(self, hidden: Tensor) -> Tensor:
        return (self.projection(hidden) / self.cap).tanh() * self.cap


class Gemma4Adapter(nn.Module):
    def __init__(
        self,
        text_model: nn.Module,
        activation_checkpointing: bool = False,
        *,
        offload_checkpoint_inputs: bool = False,
        trim_layer_cache: bool = False,
    ) -> None:
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.offload_checkpoint_inputs = offload_checkpoint_inputs
        self.trim_layer_cache = trim_layer_cache
        self.core = text_model
        self.boundary = len(text_model.layers) - text_model.config.num_kv_shared_layers
        self.radii = (0,) * text_model.config.num_kv_shared_layers
        self.step_trace = None
        self.producer_passes = self.reader_passes = 1
        self.local_alpha = None
        if not 0 < self.boundary < len(text_model.layers):
            raise ValueError("Gemma text backbone must have a shared-KV suffix")

    def forward(
        self,
        ids: Tensor,
        offsets: RowIds,
        targets: RowIds,
        *,
        mode: Mode = "exact",
        replay_radius: int | None = None,
    ) -> Tensor:
        """Return final text hidden states for the supervised packed positions."""
        core = self.core
        if self.local_alpha is None and mode == "replay" and replay_radius is None:
            replay_radius = 0
        plan = reader_plan(targets, offsets, self.radii, mode=mode, replay_radius=replay_radius)
        if ids.shape != (offsets[-1],):
            raise ValueError("packed ids must match offsets")
        if not targets:
            return core.embed_tokens(ids[:0])
        rows = torch.arange(len(ids), device=ids.device)
        segments = torch.bucketize(rows, ids.new_tensor(offsets[1:]), right=True)
        pos = (rows - ids.new_tensor(offsets[:-1])[segments])[None]
        h = core.embed_tokens(ids[None])
        ple = None
        if core.hidden_size_per_layer_input:
            ple = core.project_per_layer_inputs(h, core.get_per_layer_inputs(ids[None], h))
        angles = {kind: core.rotary_emb(h, pos, kind) for kind in core.unique_layer_types}
        spans = h.is_cuda and h.dtype in (torch.float16, torch.bfloat16)
        sparse_backend = not spans and (h.is_cuda or len(rows) > 2048)
        backend = "flex_attention" if sparse_backend else "sdpa"
        if spans:
            from transformers import AttentionInterface

            backend = "lossslice_gemma_spans"
            AttentionInterface.register(backend, packed_attention)
        if sparse_backend and not h.is_cuda:
            from transformers import AttentionInterface

            backend = "lossslice_cpu_blocks"
            AttentionInterface.register(backend, _cpu_packed_attention)
        if core.config._attn_implementation != backend:
            core.set_attn_implementation(backend)
        cache = {}
        masks = {}
        active = rows
        trace = self.step_trace
        save_inputs = nullcontext
        if (
            self.offload_checkpoint_inputs
            and self.activation_checkpointing
            and torch.is_grad_enabled()
        ):
            save_inputs = partial(torch.autograd.graph.save_on_cpu, pin_memory=h.is_cuda)
        trim_layers = self.trim_layer_cache and self.activation_checkpointing and h.is_cuda
        producers = tuple(range(self.boundary)) * self.producer_passes
        readers = tuple(range(self.boundary, len(core.layers))) * self.reader_passes
        for visit, i in enumerate(producers + readers):
            layer = core.layers[i]
            if i == 0:
                cache = {}  # Only the final producer pass publishes its anchor bank.
            if visit == len(producers):
                if trace is not None:
                    trace.mark("producer_fwd_end")
                    slots = tuple(cache)
                    entries = tuple(value for pair in cache.values() for value in pair)
                    h, *entries = trace.anchor("producer_bwd_start", h, *entries)
                    cache = {
                        name: (entries[2 * j], entries[2 * j + 1]) for j, name in enumerate(slots)
                    }
                    (h,) = trace.anchor("relocate_bwd_end", h)
                active = ids.new_tensor(plan.rows[0])
                if mode != "full":
                    h = h[:, active]
                if trace is not None:
                    (h,) = trace.anchor("relocate_bwd_start", h)
                    trace.mark("relocate_fwd_end")
            kind = core.config.layer_types[i]
            radius = core.config.sliding_window - 1 if kind == "sliding_attention" else -1
            reader = visit - len(producers)
            writing = reader >= 0 and self.radii[reader]
            if reader >= 0 and self.local_alpha is not None:
                active = ids.new_tensor(plan.rows[reader])
            key = (i >= self.boundary, radius)
            if reader >= 0 and self.local_alpha is not None:
                key = (key, plan.rows[reader], plan.rows[reader + 1])
            if key not in masks:
                window = ids.new_tensor(radius)
                if writing:
                    masks[key] = writeback_window(
                        plan.rows[reader],
                        plan.rows[reader + 1],
                        offsets,
                        self.radii[reader],
                        radius if self.local_alpha == 0.5 else None,
                    )
                elif spans:
                    selected = plan.rows[reader] if reader >= 0 else tuple(range(len(rows)))
                    masks[key] = (
                        # Preserve the dense FlashAttention key-tile order in sliding readers.
                        # The window predicate masks any extra keys before the true lower bound.
                        Runs.build(selected, offsets, radius, key_alignment=64)
                        if radius >= 0
                        else GlobalChunks(selected, offsets)
                    )
                elif sparse_backend:
                    masks[key] = flex_mask(active, rows, segments, window)
                else:
                    allowed = visible(active[:, None], rows[None], segments, window)
                    masks[key] = h.new_zeros(allowed.shape).masked_fill(~allowed, -torch.inf)[
                        None, None
                    ]
            # Native producers publish KV by mutating the dictionary. Each replay
            # gets its own shallow copy so it cannot overwrite another layer's keys.
            per_layer = ple[:, active, i] if ple is not None else None
            positions = pos[:, active]
            rotary = tuple(a[:, active] for a in angles[kind])
            # PyTorch's non-reentrant input saver only releases top-level tensors
            # after backward. Keep shared KV values and rotary tensors out of the
            # Python containers captured by its recompute closure.
            slots = tuple(cache)
            kv_values = tuple(value for pair in cache.values() for value in pair)
            with save_inputs():
                h, cache = run_layer(
                    self.activation_checkpointing,
                    _gemma_layer,
                    layer,
                    masks[key],
                    trim_layers,
                    slots,
                    h,
                    per_layer,
                    positions,
                    *rotary,
                    *kv_values,
                )
        if self.local_alpha is not None:
            active = ids.new_tensor(plan.rows[-1])
        selected = torch.searchsorted(active, ids.new_tensor(targets))
        hidden = core.norm(h[:, selected])[0]
        if trace is not None:
            trace.mark("consumer_fwd_end")
            (hidden,) = trace.anchor("consumer_bwd_start", hidden)
        return hidden


def _gemma_layer(
    layer: nn.Module,
    mask: object,
    trim_cache: bool,
    slots: tuple[str, ...],
    hidden: Tensor,
    per_layer: Tensor | None,
    positions: Tensor,
    cosine: Tensor,
    sine: Tensor,
    *kv_values: Tensor,
) -> tuple[Tensor, dict]:
    if trim_cache:
        trim_layer_cuda_cache()
    # FSDP can rebuild ordinary pytrees, discarding the producer's mutations.
    published = UserDict(
        {name: (kv_values[2 * i], kv_values[2 * i + 1]) for i, name in enumerate(slots)}
    )
    hidden = layer(
        hidden,
        per_layer,
        shared_kv_states=published,
        position_ids=positions,
        position_embeddings=(cosine, sine),
        attention_mask=mask,
        past_key_values=None,
    )
    return hidden, published.data

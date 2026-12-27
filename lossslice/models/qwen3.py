"""Controlled Shared-KV variants built from native HF decoder layers."""

from itertools import pairwise
from math import sqrt
from typing import Literal

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..ops.context import Context
from ..ops.masks import sparse_attention
from ..planner.dependency import Mode, RowIds, reader_plan
from ..planner.layout import Layout
from .recompute import run_layer

Family = Literal["hysparse2", "deepseek_v41"]


def _project(attn, h, kind):
    projection = getattr(attn, kind + "_proj")(h)
    heads = projection.unflatten(-1, (-1, attn.head_dim))
    norm = getattr(attn, kind + "_norm", None)
    return (norm(heads) if norm is not None else heads).transpose(1, 2)


def _rotate(heads, angles):
    cos, sin = (a.unsqueeze(1) for a in angles)
    width = cos.shape[-1]
    active, tail = heads.split((width, heads.size(-1) - width), dim=-1)
    x, y = active.chunk(2, dim=-1)
    return torch.cat((active * cos + torch.cat((-y, x), -1) * sin, tail), -1)


def _kv(attn, h, angles):
    return _rotate(_project(attn, h, "k"), angles), _project(attn, h, "v")


class ControlledSharedKV(nn.Module):
    """Retain the native embeddings, producer, MLP/MoE, norms and output head."""

    model_types: tuple[str, ...] = ()

    def __init__(
        self,
        model: nn.Module,
        family: Family,
        reader_sources: RowIds | None = None,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if model.config.model_type not in self.model_types:
            raise ValueError("unexpected Hugging Face model family")
        self.activation_checkpointing = activation_checkpointing
        self.decoder_checkpoint_layers = 1
        self.step_trace = None
        self.influence_probe = None
        self.producer_passes = self.reader_passes = 1
        self.model = model
        depth = len(model.model.layers)
        self.boundary = depth // 2
        if not self.boundary or depth != 2 * self.boundary:
            raise ValueError("controlled variants require equal producer/reader depth")
        n = self.boundary
        if family == "deepseek_v41":
            if reader_sources is not None:
                raise ValueError("the SWA variant has one fixed global source")
            self.sources = (n - 1,) * n
            self.radii = (127,) * n
        elif family == "hysparse2":
            # Each group reads the last producer in its depth interval.
            groups = min(3, n)
            self.sources = (
                tuple(((i * groups // n + 1) * n - 1) // groups for i in range(n))
                if reader_sources is None
                else reader_sources
            )
            if len(self.sources) != n or any(not 0 <= i < n for i in self.sources):
                raise ValueError("supply one producer index per reader")
            self.radii = (0,) * n
        else:
            raise ValueError(f"unknown family {family}")

    def forward(
        self,
        ids: Tensor,
        offsets: RowIds,
        targets: RowIds,
        *,
        mode: Mode = "exact",
        replay_radius: int | None = None,
        cp_group: torch.distributed.ProcessGroup | None = None,
        cp_rank: int = 0,
        cp_world: int = 1,
        balance: bool = True,
        return_hidden: bool = False,
        prefix_length: int = 0,
    ) -> Tensor:
        """Return rank-local supervised rows. Sum replicated weight gradients over CP."""
        plan = reader_plan(targets, offsets, self.radii, mode=mode, replay_radius=replay_radius)
        if ids.shape != (offsets[-1],):
            raise ValueError("expected packed token IDs matching offsets")
        core = self.model.model
        if not targets:
            result = core.norm(core.embed_tokens(ids[:0]))
            return result if return_hidden else self.model.lm_head(result)
        dense = tuple(range(len(ids)))
        rows = torch.arange(len(ids), device=ids.device)
        segments = torch.bucketize(rows, ids.new_tensor(offsets[1:]), right=True)
        ctx = Context(offsets, segments, cp_rank, cp_world, cp_group, balance)
        owned = ctx.layout(dense, owner=True)
        if prefix_length < 0 or any(b - a <= prefix_length for a, b in pairwise(offsets)):
            raise ValueError("the common prefix must leave a suffix for each trajectory")
        aliases = list(dense)
        for start in offsets[1:-1]:
            if prefix_length and not torch.equal(
                ids[:prefix_length], ids[start : start + prefix_length]
            ):
                raise ValueError("grouped trajectories have different prefix tokens")
            aliases[start : start + prefix_length] = range(prefix_length)
        producer = ctx.layout(tuple(i for i in dense if aliases[i] == i), owner=True)
        repeated = Layout(tuple(tuple(aliases[i] for i in part) for part in owned.parts))

        def expand(tensor: Tensor) -> Tensor:
            return ctx.move(tensor, producer, repeated) if prefix_length else tensor

        source_rows = ctx.ids(producer)
        hidden = core.embed_tokens(ids[source_rows][None])
        pos = (rows - ids.new_tensor(offsets[:-1])[segments])[None]
        angles = core.rotary_emb(hidden, pos)

        def rotary(indices: Tensor) -> tuple[Tensor, ...]:
            return tuple(angle[:, indices] for angle in angles)

        producer_angles = rotary(source_rows)

        def produce(hidden: Tensor, layer: nn.Module) -> Tensor:
            attn = layer.self_attn
            normed = layer.input_layernorm(hidden)
            query = _rotate(_project(attn, normed, "q"), producer_angles)
            kv = _kv(attn, normed, producer_angles)
            if prefix_length:
                kv = tuple(expand(t.transpose(1, 2)).transpose(1, 2) for t in kv)
            window = getattr(attn, "sliding_window", None)
            out = ctx.attend(
                query, kv, producer, owned, window - 1 if window else None, attn.scaling
            )
            hidden = hidden + attn.o_proj(out.transpose(1, 2).flatten(2))
            return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        boundary_states = {}
        for visit in range(self.boundary * self.producer_passes):
            i = visit % self.boundary
            hidden = run_layer(self.activation_checkpointing, produce, hidden, core.layers[i])
            if visit // self.boundary == self.producer_passes - 1 and i in self.sources:
                boundary_states[i] = expand(hidden)

        probe = self.influence_probe
        if probe is not None:
            if prefix_length or self.reader_passes != 1 or not all(self.radii):
                raise ValueError("influence requires one local Reader and no prefix alias")
            hidden = probe.watch(hidden, source_rows)
        trace = self.step_trace
        if trace is not None:
            trace.mark("producer_fwd_end")
            sources = tuple(boundary_states)
            hidden, *bridge_states = trace.anchor(
                "producer_bwd_start", hidden, *(boundary_states[key] for key in sources)
            )
            boundary_states = dict(zip(sources, bridge_states, strict=True))
            (hidden,) = trace.anchor("relocate_bwd_end", hidden)
        layouts = tuple(ctx.layout(part) for part in plan.rows)
        hidden = ctx.move(expand(hidden), owned, layouts[0])
        if trace is not None:
            (hidden,) = trace.anchor("relocate_bwd_start", hidden)
            trace.mark("relocate_fwd_end")
        route_meter = getattr(self, "route_meter", None)

        def read(
            hidden: Tensor,
            layer: nn.Module,
            before: Layout,
            after: Layout,
            boundary_kv: tuple[Tensor, Tensor],
            radius: int,
            visit: int,
        ) -> Tensor:
            attn = layer.self_attn
            residual = ctx.move(hidden, before, after)
            normed = layer.input_layernorm(residual)
            query = _rotate(_project(attn, normed, "q"), rotary(ctx.ids(after)))
            out = ctx.attend(query, boundary_kv, after, owned, None, attn.scaling, sparse_attention)
            if radius:
                local_norm = normed if before == after else layer.input_layernorm(hidden)
                local_kv = _kv(attn, local_norm, rotary(ctx.ids(before)))
                if probe is not None:
                    probe.record(
                        layer, query, local_kv[0], ctx, after, before, radius, attn.scaling
                    )
                nearby = ctx.attend(
                    query, local_kv, after, before, radius, attn.scaling, sparse_attention
                )
                out = (out + nearby) / sqrt(2)
            residual = residual + attn.o_proj(out.transpose(1, 2).flatten(2))
            # Carry the logical visit through checkpoint replay of a tied module.
            if route_meter is not None:
                route_meter.visit = visit
            return residual + layer.mlp(layer.post_attention_layernorm(residual))

        def read_block(hidden: Tensor, layers: tuple) -> Tensor:
            for layer_args in layers:
                hidden = read(hidden, *layer_args)
            return hidden

        shared = {}
        block = []
        for i in range(self.boundary * self.reader_passes):
            physical = i % self.boundary
            layer = core.layers[self.boundary + physical]
            source = self.sources[physical]
            if source not in shared:
                shared[source] = _kv(
                    layer.self_attn, boundary_states[source], rotary(ctx.ids(owned))
                )
            args = (layer, layouts[i], layouts[i + 1], shared[source], self.radii[i], i)
            if self.decoder_checkpoint_layers == 1:
                hidden = run_layer(self.activation_checkpointing, read, hidden, *args)
                continue
            block.append(args)
            if len(block) == self.decoder_checkpoint_layers or i == len(self.radii) - 1:
                hidden = run_layer(self.activation_checkpointing, read_block, hidden, tuple(block))
                block.clear()
        active = core.norm(ctx.move(hidden, layouts[-1], ctx.layout(targets)))[0]
        if trace is not None:
            trace.mark("consumer_fwd_end")
            (active,) = trace.anchor("consumer_bwd_start", active)
        return active if return_hidden else self.model.lm_head(active)


class Qwen3Adapter(ControlledSharedKV):
    """Wrap Qwen3ForCausalLM or Qwen3MoeForCausalLM without replacing experts."""

    model_types = ("qwen3", "qwen3_moe")

    def tile_dense_mlp(self, rows: int) -> None:
        """Tile transient row-wise FFN tensors within each native FSDP module."""
        if rows < 1 or self.model.config.model_type != "qwen3":
            raise ValueError("row tiling requires a positive size and a Dense Qwen3 checkpoint")
        for layer in self.model.model.layers:
            layer.mlp = TiledDenseMLP(layer.mlp, rows)


class TiledDenseMLP(nn.Module):
    """Keep Qwen3's projection parameters while limiting per-row FFN intermediates."""

    def __init__(self, native: nn.Module, rows: int) -> None:
        super().__init__()
        self.gate_proj = native.gate_proj
        self.up_proj = native.up_proj
        self.down_proj = native.down_proj
        self.act_fn = native.act_fn
        self.rows = rows
        self.training = native.training

    def _project(self, hidden: Tensor) -> Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden))

    def forward(self, hidden: Tensor) -> Tensor:
        if hidden.size(-2) <= self.rows:
            return self._project(hidden)
        tiles = hidden.split(self.rows, dim=-2)
        if torch.is_grad_enabled():
            return torch.cat(
                [checkpoint(self._project, tile, use_reentrant=False) for tile in tiles], dim=-2
            )
        return torch.cat([self._project(tile) for tile in tiles], dim=-2)

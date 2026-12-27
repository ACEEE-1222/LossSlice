"""Native SambaY reader slicing. Producer history stays private to each packed sample."""

from itertools import groupby, pairwise

import torch
from torch import Tensor, nn

from ..planner.dependency import Mode, RowIds, reader_plan
from .recompute import run_layer


def _read(layer, hidden, ssm, kv, rows):
    """GMU is pointwise. Native cross-attention needs bottom-right aligned keys."""
    if layer.use_mamba:
        return layer(hidden, use_cache=False, ssm_output=ssm, yoco_key_values=kv)[0]
    residual = hidden
    normed = layer.input_layernorm(hidden.to(layer.input_layernorm.weight.dtype))
    parts = []
    for _, group in groupby(enumerate(rows), key=lambda item: item[1] - item[0]):
        run = list(group)
        first, last = run[0][0], run[-1][0] + 1
        end = run[-1][1] + 1
        prefix = tuple(t[:, :, :end] for t in kv)
        parts.append(
            layer.attn(
                hidden_states=normed[:, first:last], use_cache=False, yoco_key_values=prefix
            )[0]
        )
    hidden = residual + layer.resid_attn_dropout(torch.cat(parts, dim=1))
    norm = layer.post_attention_layernorm
    return hidden + layer.resid_mlp_dropout(layer.mlp(norm(hidden.to(norm.weight.dtype))))


class Phi4Adapter(nn.Module):
    def __init__(self, core: nn.Module, activation_checkpointing: bool = False) -> None:
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.core = core
        self.boundary = next(i for i, layer in enumerate(core.layers) if layer.yoco_cross)

    def forward(
        self, ids: Tensor, offsets: RowIds, targets: RowIds, *, mode: Mode = "exact"
    ) -> Tensor:
        """Return supervised hidden states using the checkpoint's own layers and weights."""
        core = self.core
        depth = len(core.layers) - self.boundary
        plan = reader_plan(
            targets, offsets, (0,) * depth, mode=mode, replay_radius=0 if mode == "replay" else None
        )
        if ids.shape != (offsets[-1],):
            raise ValueError("packed ids must match offsets")
        results = []
        for start, stop in pairwise(offsets):
            labels = tuple(row - start for row in targets if start <= row < stop)
            if not labels:
                continue
            rows = tuple(row - start for row in plan.rows[0] if start <= row < stop)
            h = core.embed_tokens(ids[None, start:stop])
            ssm = kv = None
            for layer in core.layers[: self.boundary]:
                h, ssm, kv = run_layer(
                    self.activation_checkpointing,
                    layer,
                    h,
                    use_cache=False,
                    ssm_output=ssm,
                    yoco_key_values=kv,
                )
            selected = ids.new_tensor(rows)
            h, ssm = h[:, selected], ssm[:, selected]
            for layer in core.layers[self.boundary :]:
                h = run_layer(self.activation_checkpointing, _read, layer, h, ssm, kv, rows)
            idx = torch.searchsorted(selected, ids.new_tensor(labels))
            results.append(core.final_layernorm(h[:, idx].to(core.final_layernorm.weight.dtype))[0])
        return torch.cat(results) if results else core.embed_tokens(ids[:0])

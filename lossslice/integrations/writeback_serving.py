"""Serving utilities for the controlled Gemma variant only. TP1, Triton, eager."""

import json
import os
from copy import copy
from pathlib import Path

import torch
from torch import nn

from ..trainers.pack_plan import file_sha

LAYERS = tuple(i for i in range(24, 42) if i % 6 != 5)
PROJECTIONS = ("k_proj.weight", "v_proj.weight", "k_norm.weight")


def cut_recent(indptr, indices, limit=128):
    """Restrict already translated Triton SWA slots to the most recent keys per request.

    Decode metadata already contains the current row. Extend instead uses the
    per-layer causal radius, which counts predecessors only.
    """
    if limit < 1 or indptr.ndim != 1 or indices.ndim != 1:
        raise ValueError("invalid decode metadata")
    length = (indptr[1:] - indptr[:-1]).clamp(max=limit)
    head = indptr[1:] - length
    offset = torch.arange(limit, device=indptr.device, dtype=indptr.dtype)
    valid = offset[None, :] < length[:, None]
    refs = (head[:, None] + offset[None, :])[valid]
    new = torch.cat((indptr.new_zeros(1), length.cumsum(0, dtype=indptr.dtype)))
    return new, indices.index_select(0, refs.long())


def clipped_metadata(meta):
    indptr, indices = cut_recent(meta.window_kv_indptr, meta.window_kv_indices)
    out = copy(meta)
    out.window_kv_indptr = indptr
    out.window_kv_indices = indices
    if getattr(meta, "window_kv_offsets", None) is not None:
        before = meta.window_kv_indptr.diff()
        out.window_kv_offsets = meta.window_kv_offsets + (before - indptr.diff())
    return out


class Blend(nn.Module):
    """Produce one local window and optionally read the immutable sliding anchor."""

    def __init__(self, anchor, layer_id, alpha):
        super().__init__()
        if anchor.layer_id != 22 or layer_id not in LAYERS or alpha not in (1.0, 0.5):
            raise ValueError("unexpected controlled Reader")
        self.local = copy(anchor)
        self.local.layer_id = layer_id
        self.local.sliding_window_size = 127
        self.anchor = anchor if alpha == 0.5 else None
        self.layer_id = layer_id

    def forward(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        return self.compute(get_attn_backend(), q, k, v, forward_batch, save_kv_cache, **kwargs)

    def compute(self, backend, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
        if k is None or v is None or not save_kv_cache:
            raise RuntimeError("missing current local writeback")
        if type(backend).__name__ != "TritonAttnBackend":
            raise RuntimeError(type(backend).__name__)
        meta = backend.forward_metadata
        try:
            if forward_batch.forward_mode.is_decode():
                # One compact index per batch. Graph capture/replay is disabled.
                if self.layer_id == 24:
                    forward_batch.lossslice_swa = clipped_metadata(meta)
                backend.forward_metadata = forward_batch.lossslice_swa
            elif not forward_batch.forward_mode.is_extend():
                raise RuntimeError("unexpected actor mode")
            y = self.local(q, k, v, forward_batch, save_kv_cache=True, **kwargs)
        finally:
            backend.forward_metadata = meta
        if self.anchor is None:
            return y
        z = self.anchor(q, None, None, forward_batch, save_kv_cache=False, **kwargs)
        return (y + z) / (2**0.5)


def files(source, proof):
    local = source / "writeback.safetensors"
    if not (
        proof["count"] == 45
        and proof["alpha"] in (1.0, 0.5)
        and proof["anchor_id"] == 22
        and proof["radii"] == ([127] * 5 + [0]) * 3
        and proof["sha256"] == file_sha(local)
    ):
        raise ValueError("missing or incorrect local weights")
    return local


def serving_view(source, dest):
    """Present only the native HF backbone to the vendor loader. No weights copied."""
    extra = json.loads((source / "local_writeback.json").read_text())
    files(source, extra)
    dest.mkdir(parents=True, exist_ok=True)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "processor_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "model.safetensors",
    ):
        item = source / ("native-config.json" if name == "config.json" else name)
        if name == "processor_config.json" and not item.exists():
            continue
        link = dest / name
        if not item.is_file():
            raise FileNotFoundError(item)
        if not link.is_symlink():
            link.symlink_to(item.resolve())
        if link.resolve() != item.resolve():
            raise ValueError("inconsistent staging path")
    return extra


def settings():
    src = Path(os.environ["LOSSSLICE_WRITER"])
    proof = json.loads((src / "local_writeback.json").read_text())
    return files(src, proof), proof


@torch.no_grad()
def restore_sidecar(layers, state, alpha):
    used = set()
    for i in LAYERS:
        attn = layers[i].self_attn
        if not attn.is_kv_shared_layer or attn.kv_shared_layer_index != 22:
            raise ValueError("incompatible native sliding anchor")
        prefix = f"adapter.core.layers.{i}.self_attn."
        q = attn.q_size
        d = attn.kv_size
        fused = attn.qkv_proj.weight
        if fused.shape[0] != q + 2 * d:
            raise ValueError("TP1 unquantized qkv projection required")
        for key, dest in zip(
            PROJECTIONS, (fused[q : q + d], fused[q + d :], attn.k_norm.weight), strict=True
        ):
            name = prefix + key
            if name not in state or state[name].shape != dest.shape:
                raise ValueError(f"invalid {name}")
            dest.copy_(state[name])
            used.add(name)
        attn.is_kv_shared_layer = False
        attn.kv_shared_layer_index = None
        attn.sliding_window = 127
        attn.attn = Blend(attn.attn, i, alpha)
    if set(state) != used or len(used) != 45:
        raise ValueError("extra or missing tensors")
    return sorted(used)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Expose the native backbone for SGLang")
    parser.add_argument("export", type=Path)
    parser.add_argument("view", type=Path)
    args = parser.parse_args()
    serving_view(args.export, args.view)


if __name__ == "__main__":
    main()

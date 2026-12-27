"""Stream a rank's frozen BF16 weights directly from the unmodified DeepSeek-V4.1-Flash release."""

import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from nemo_automodel.components.models.deepseek_v41.config import DeepseekV41Config
from nemo_automodel.components.models.deepseek_v41.model import (
    BackendConfig,
    DeepseekV41ForCausalLM,
)
from nemo_automodel.components.models.deepseek_v41.state_dict_adapter import (
    _released_key,
    dequantize_checkpoint_weight,
)
from safetensors import safe_open
from torch import nn
from transformers import PreTrainedTokenizerFast

from .experts import Adapter, Routed
from .runtime import report


class Shards:
    def __init__(self, root, stack):
        self.root = Path(root)
        self.stack = stack
        self.files = {}
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    def load(self, key, span=None):
        shard = self.index[key]
        if shard not in self.files:
            self.files[shard] = self.stack.enter_context(
                safe_open(str(self.root / shard), framework="pt", device="cpu")
            )
        source = self.files[shard]
        x = source.get_tensor(key) if span is None else source.get_slice(key)[span]
        return x.to("cuda")

    def decoded(self, key, dtype=torch.bfloat16, span=None):
        w = self.load(key, span)
        if w.dtype not in (torch.int8, torch.float8_e4m3fn):
            return w.to(dtype)
        scale = self.load(key.removesuffix(".weight") + ".scale", span)
        return dequantize_checkpoint_weight(w, scale, dtype=dtype, rowwise=span is not None)


def build_model(path, layers=40):
    cfg = DeepseekV41Config.from_pretrained(path, local_files_only=True)
    cfg.vision_config.num_hidden_layers = 0
    if layers != 40:
        cfg.text_config.num_hidden_layers = layers
    tok = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
    backend = BackendConfig(
        attn="tilelang",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch_mm",
        dispatcher="torch",
        fake_balanced_gate=False,
        gate_precision="float32",
        rope_fusion=False,
    )
    with torch.device("meta"):
        model = DeepseekV41ForCausalLM(
            cfg, tokenizer=tok, backend=backend, engram_process_group=dist.group.WORLD
        )
    sinkhorn = "torch"
    if os.getenv("LS_MHC") == "1":
        from .mhc120 import enable

        enable()
        sinkhorn = "tilelang"
    for layer in model.model.layers.values():
        layer.ffn.experts = nn.Identity()
        layer.attn_hc.sinkhorn_backend = sinkhorn
        layer.ffn_hc.sinkhorn_backend = sinkhorn
    model.to_empty(device="cuda")
    model.requires_grad_(False)
    return model


@torch.no_grad()
def load_dense(model, weights):
    model.model.engram_hash.init_weights()
    entries = list(model.named_parameters()) + list(model.named_buffers())
    for name, tensor in entries:
        if name.startswith("model.engram_hash."):
            continue
        key = _released_key(name)
        if key.endswith(".engram.embed.weight"):
            size = tensor.size(0)
            start = size * dist.get_rank()
            nrows = int(model.model.layers[key.split(".")[1]].engram.num_embeddings)
            tensor.zero_()
            for j in range(0, size, 131072):
                stop = min(j + 131072, size, nrows - start)
                if j >= stop:
                    break
                data = weights.decoded(key, tensor.dtype, slice(start + j, start + stop))
                tensor[j:stop].copy_(data)
        elif key in weights.index:
            data = weights.decoded(key, tensor.dtype)
            if tensor.shape != data.shape:
                raise ValueError((key, tensor.shape, data.shape))
            tensor.copy_(data)
        elif key.endswith((".tokens_per_expert", ".local_tokens_per_expert")):
            tensor.zero_()
        else:
            raise KeyError((name, key, list(tensor.shape)))
    mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, "cuda")
    for layer in model.model.layers.values():
        if layer.engram is not None:
            layer.engram.embed.parallelize_weight(mesh)
    assert not any(p.is_meta for p in model.parameters())


@torch.no_grad()
def load_experts(weights, layer_id, group):
    width = 384 // dist.get_world_size(group)
    start = width * dist.get_rank(group)
    up = torch.empty((width, 4608, 5120), dtype=torch.bfloat16, device="cuda")
    down = torch.empty((width, 5120, 2304), dtype=up.dtype, device=up.device)
    for j in range(width):
        prefix = f"layers.{layer_id}.ffn.experts.{start + j}."
        up[j, :2304].copy_(weights.decoded(prefix + "w1.weight"))
        up[j, 2304:].copy_(weights.decoded(prefix + "w3.weight"))
        down[j].copy_(weights.decoded(prefix + "w2.weight"))
    return up, down


def load(path, group, layers=40, grouped=True):
    started = time.monotonic()
    model = build_model(path, layers)
    report(phase="allocated", gb=torch.cuda.memory_allocated() / 1e9)
    with ExitStack() as stack:
        weights = Shards(path, stack)
        load_dense(model, weights)
        torch.cuda.synchronize()
        report(phase="loaded_nonexpert", seconds=time.monotonic() - started)
        for num, layer in enumerate(model.model.layers.values()):
            up, down = load_experts(weights, num, group)
            layer.ffn.experts = Routed(group, up, down, num, grouped)
            for slot, key in enumerate(("wq_a", "wq_b", "wkv", "wo_b")):
                base = getattr(layer.attn, key)
                setattr(layer.attn, key, Adapter(base.weight, seed=121_400 + num * 4 + slot))
            if num % 10 == 9 or num + 1 == layers:
                torch.cuda.synchronize()
                report(
                    phase="load",
                    layers=num + 1,
                    gb=torch.cuda.memory_allocated() / 1e9,
                    seconds=time.monotonic() - started,
                )
    return model.train()

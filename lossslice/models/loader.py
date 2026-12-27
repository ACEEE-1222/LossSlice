"""Load native Qwen and GLM weights directly into sharded controlled models."""

import json
import re
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.distributed import group
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    OffloadPolicy,
    fully_shard,
)
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from ..config import Experiment
from ..ops.experts import shard_experts
from ..planner.dependency import Mode
from ..trainers.runtime import Packed, Parallel, load_model
from ..trainers.sft import selected_logprobs
from .gemma4 import Gemma4Adapter
from .glm4_moe import Glm4MoeAdapter
from .qwen3 import ControlledSharedKV, Qwen3Adapter, TiledDenseMLP

EXPERT_WEIGHT = re.compile(r"(model\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)")


class ShardedPolicy(nn.Module):
    """Keep the output projection and loss inside the FSDP root's forward."""

    def __init__(self, adapter: ControlledSharedKV | Gemma4Adapter) -> None:
        super().__init__()
        self.adapter = adapter

    def forward(
        self,
        packed: Packed,
        parallel: Parallel,
        *,
        mode: Mode,
        balance: bool = True,
        replay_radius: int | None = None,
        prefix_length: int = 0,
        logits: bool = False,
        logit_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs = packed.ids, packed.offsets, packed.targets
        if isinstance(self.adapter, Gemma4Adapter):
            if (
                parallel.cp_world != 1
                or prefix_length
                or (replay_radius is not None and self.adapter.local_alpha is None)
            ):
                raise ValueError("native Gemma uses independent packed CP=1 samples")
            hidden = self.adapter(*inputs, mode=mode, replay_radius=replay_radius)
            head = self.adapter.lm_head
        else:
            hidden = self.adapter(
                *inputs,
                mode=mode,
                replay_radius=replay_radius,
                cp_group=parallel.group,
                cp_rank=parallel.cp_rank,
                cp_world=parallel.cp_world,
                balance=balance,
                prefix_length=prefix_length,
                return_hidden=True,
            )
            head = self.adapter.model.lm_head
        if logits:
            return head(hidden if logit_indices is None else hidden.index_select(0, logit_indices))
        gold = packed.gold[packed.indices(parallel, balance)]
        return selected_logprobs(hidden, head, gold, 128)


def _local_target(param):
    if not isinstance(param, DTensor):
        raise ValueError("checkpoint parameter is outside the DP sharding policy")
    if param.placements != (Shard(0),):
        raise ValueError(f"unsupported DP tensor placement: {param.placements}")
    shape, offsets = compute_local_shape_and_global_offset(
        param.shape, param.device_mesh, param.placements
    )
    return param.to_local(), shape, offsets


def _source_slice(name, shape, offsets, idx, handles):
    if name not in idx:
        raise KeyError(f"checkpoint lacks {name}")
    storage = handles[idx[name]].get_slice(name)
    region = tuple(
        slice(start, start + length) for start, length in zip(offsets, shape, strict=True)
    )
    return storage[region]


def _copy_expert(target, name, shape, offsets, ep_rank, experts_per_rank, idx, handles):
    root, kind = EXPERT_WEIGHT.fullmatch(name).groups()
    if offsets[1:] != (0, 0):
        raise ValueError("expected whole local expert matrix shards")
    first = ep_rank * experts_per_rank + offsets[0]
    for j in range(shape[0]):
        expert = target[j]
        if kind == "gate_up_proj":
            for projection, half in zip(("gate", "up"), expert.chunk(2, dim=0), strict=True):
                key = f"{root}.{first + j}.{projection}_proj.weight"
                half.copy_(_source_slice(key, tuple(half.shape), (0, 0), idx, handles))
        else:
            key = f"{root}.{first + j}.down_proj.weight"
            expert.copy_(_source_slice(key, tuple(expert.shape), (0, 0), idx, handles))


@torch.no_grad()
def _restore(net: nn.Module, directory: str, parallel: Parallel) -> int:
    directory = Path(directory)
    idx = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    experts = getattr(net.config, "n_routed_experts", None) or getattr(net.config, "num_experts", 0)
    experts_per_rank = experts // parallel.cp_world
    copied = 0
    with ExitStack() as stack:
        handles = {
            shard: stack.enter_context(safe_open(directory / shard, framework="pt"))
            for shard in sorted(set(idx.values()))
        }
        for name, param in net.named_parameters():
            dest, shape, offsets = _local_target(param)
            shape, offsets = tuple(shape), tuple(offsets)
            if EXPERT_WEIGHT.fullmatch(name):
                if name in idx:
                    original = list(offsets)
                    original[0] += parallel.cp_rank * experts_per_rank
                    dest.copy_(_source_slice(name, shape, tuple(original), idx, handles))
                else:
                    _copy_expert(
                        dest, name, shape, offsets, parallel.cp_rank, experts_per_rank, idx, handles
                    )
            else:
                dest.copy_(_source_slice(name, shape, offsets, idx, handles))
            copied += dest.numel()
        for name, buf in net.named_buffers():
            if name in idx:
                shape = tuple(buf.shape)
                buf.copy_(_source_slice(name, shape, (0,) * buf.ndim, idx, handles))
            elif not name.endswith("inv_freq"):
                raise ValueError(f"unsupported GLM checkpoint buffer {name}")
    return copied


def load_sharded_checkpoint(
    cfg: Experiment,
    family: str,
    parallel: Parallel,
    *,
    dtype: torch.dtype,
    forward_dtype: torch.dtype | None = None,
    cpu_offload: bool = False,
    mlp_tile_rows: int = 0,
    non_expert_world_shard: bool = False,
    decoder_checkpoint_layers: int = 1,
) -> tuple[ShardedPolicy, int]:
    """Load controlled local weight shards without materializing the full checkpoint."""
    from transformers import AutoConfig, AutoModelForCausalLM

    device = torch.device(cfg.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    config = AutoConfig.from_pretrained(cfg.checkpoint, local_files_only=True)
    dense = config.model_type == "qwen3"
    supported = ("qwen3", "qwen3_moe", "glm4_moe")
    if config.model_type != cfg.model or config.model_type not in supported:
        raise ValueError("checkpoint architecture must match the Qwen or GLM runtime model")
    if decoder_checkpoint_layers < 1:
        raise ValueError("decoder checkpoint layer count must be positive")
    if mlp_tile_rows < 0 or (mlp_tile_rows and config.model_type not in {"qwen3", "glm4_moe"}):
        raise ValueError("MLP row tiling requires Dense Qwen3 or GLM-4.5-Air")
    if cfg.ep != (1 if dense else parallel.cp_world):
        raise ValueError("expected native Qwen dense with EP=1 or native MoE with EP=CP")
    if non_expert_world_shard and (dense or parallel.dp_mesh is None or parallel.cp_world == 1):
        raise ValueError("WORLD non-expert sharding requires a distributed MoE with EP=CP>1")
    mesh = parallel.dp_mesh
    if non_expert_world_shard or (dense and parallel.cp_world > 1):
        mesh = DeviceMesh.from_group(group.WORLD, device_type=device.type)
        parallel.full_shard_mesh = mesh
    with torch.device("meta"):
        net = AutoModelForCausalLM.from_config(config, dtype=dtype)
        wrapper = Glm4MoeAdapter if config.model_type == "glm4_moe" else Qwen3Adapter
        adapter = wrapper(net, family, activation_checkpointing=cfg.activation_checkpointing)
        adapter.decoder_checkpoint_layers = decoder_checkpoint_layers
        if mlp_tile_rows and dense:
            adapter.tile_dense_mlp(mlp_tile_rows)
        if mlp_tile_rows and config.model_type == "glm4_moe":
            for layer in net.model.layers:
                if hasattr(layer.mlp, "shared_experts"):
                    layer.mlp.shared_experts = TiledDenseMLP(
                        layer.mlp.shared_experts, mlp_tile_rows
                    )
                else:
                    layer.mlp = TiledDenseMLP(layer.mlp, mlp_tile_rows)
        shard_experts(adapter, cfg, parallel)
        policy = ShardedPolicy(adapter)
    parallel.expert_parameters = {
        name for name, _ in policy.named_parameters() if ".mlp.experts." in name
    }
    mp = MixedPrecisionPolicy(param_dtype=forward_dtype, reduce_dtype=torch.float32)
    offload = CPUOffloadPolicy(pin_memory=False) if cpu_offload else OffloadPolicy()
    for layer in net.model.layers:
        if non_expert_world_shard and hasattr(layer.mlp, "experts"):
            fully_shard(
                layer.mlp.experts,
                mesh=parallel.dp_mesh,
                reshard_after_forward=True,
                mp_policy=mp,
                offload_policy=offload,
            )
        # Controlled layers enter attention projections directly, without a
        # native layer forward to run the FSDP root for those projection weights.
        for module in (*layer.self_attn.children(), layer.mlp):
            if any(True for _ in module.parameters()):
                fully_shard(
                    module,
                    mesh=mesh,
                    reshard_after_forward=True,
                    mp_policy=mp,
                    offload_policy=offload,
                )
    fully_shard(
        policy,
        mesh=mesh,
        reshard_after_forward=True,
        mp_policy=mp,
        offload_policy=offload,
    )
    policy.to_empty(device=torch.device("cpu") if cpu_offload else device)
    if cpu_offload:
        for module in net.modules():
            for name, buffer in module.named_buffers(recurse=False):
                setattr(module, name, buffer.to(device))
    with torch.device(device):
        net.model.rotary_emb = type(net.model.rotary_emb)(config=config)
    local_elements = _restore(net, cfg.checkpoint, parallel)
    return policy, local_elements


def load_sharded_gemma(
    cfg: Experiment, parallel: Parallel, *, writeback: float | None = None
) -> ShardedPolicy:
    """FSDP2-shard native Gemma without changing checkpoint parameter names."""
    if cfg.model != "gemma4" or parallel.cp_world != 1 or parallel.dp_world < 2:
        raise ValueError("the native Gemma trainer requires FSDP2 data parallelism")
    adapter = load_model(cfg, "hysparse2")
    if writeback is not None:
        from .gemma_writeback import install

        install(adapter, writeback)
    adapter.activation_checkpointing = cfg.activation_checkpointing
    policy = ShardedPolicy(adapter)
    native = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    root = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in adapter.core.layers:
        fully_shard(layer, mesh=parallel.dp_mesh, reshard_after_forward=True, mp_policy=native)
    fully_shard(policy, mesh=parallel.dp_mesh, reshard_after_forward=True, mp_policy=root)
    return policy

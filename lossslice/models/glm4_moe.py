"""GLM-4.5-Air controlled readers, VeOmni registration and expert packing."""

import re
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor

from .qwen3 import ControlledSharedKV


class Glm4MoeAdapter(ControlledSharedKV):
    model_types = ("glm4_moe",)


def _glm_class(architecture):
    from transformers import Glm4MoeForCausalLM, Glm4MoeModel

    return {"Glm4MoeForCausalLM": Glm4MoeForCausalLM, "Glm4MoeModel": Glm4MoeModel}[architecture]


def register_veomni(registry: Any = None) -> Callable[[str], type]:
    """Install the HF class resolver when VeOmni has no native glm4_moe entry."""
    if registry is None:
        from veomni.models.registry import MODELING_REGISTRY

        registry = MODELING_REGISTRY
    if "glm4_moe" not in registry.valid_keys():
        registry.register("glm4_moe", _glm_class)
    return registry["glm4_moe"]


_EXPERT = re.compile(r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight")
_LAYER = re.compile(r"(?:model\.)?layers\.(\d+)\.")


def pack_experts(
    weights: Mapping[str, Tensor], num_experts: int, depth: int
) -> tuple[dict[str, Tensor], tuple[str, ...]]:
    """Convert complete layers; return packed weights and names of skipped MTP tensors.

    Call per layer when streaming large checkpoints. Shared-expert parameters
    and router parameters pass through with their original names and storage.
    """
    result = {}
    groups = {}
    skipped = []
    for name, value in weights.items():
        layer = _LAYER.match(name)
        if layer and int(layer[1]) == depth:
            skipped.append(name)
            continue
        match = _EXPERT.fullmatch(name)
        if match:
            groups.setdefault(match[1], {})[int(match[2]), match[3]] = value
        else:
            result[name] = value
    for prefix, parts in groups.items():
        if set(parts) != {(i, p) for i in range(num_experts) for p in ("gate", "up", "down")}:
            raise ValueError(f"incomplete routed expert weights for {prefix}")
        for output in ("gate_up_proj", "down_proj"):
            name = f"{prefix}.{output}"
            if name in result:
                raise ValueError(f"mixed packed and unpacked weights for {name}")
            result[name] = torch.stack(
                [
                    torch.cat((parts[i, "gate"], parts[i, "up"]))
                    if output == "gate_up_proj"
                    else parts[i, "down"]
                    for i in range(num_experts)
                ]
            )
    return result, tuple(skipped)


def unpack_experts(weights: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Reverse the HF expert layout to per-expert checkpoint tensor names."""
    result = {}
    for name, tensor in weights.items():
        prefix, _, kind = name.rpartition(".")
        if prefix.endswith(".mlp.experts") and kind in ("gate_up_proj", "down_proj"):
            for i, expert in enumerate(tensor.unbind()):
                items = (
                    zip(("gate", "up"), expert.chunk(2), strict=True)
                    if kind == "gate_up_proj"
                    else (("down", expert),)
                )
                for proj, weight in items:
                    result[f"{prefix}.{i}.{proj}_proj.weight"] = weight
        else:
            result[name] = tensor
    return result

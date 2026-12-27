"""Construct the model, process groups and frozen training inputs from one configuration."""

import importlib
import json
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..config import Experiment
from ..models.gemma4 import Gemma4Adapter, SoftcapHead
from ..models.glm4_moe import Glm4MoeAdapter
from ..models.phi4 import Phi4Adapter
from ..models.qwen3 import ControlledSharedKV, Qwen3Adapter
from ..ops.gradient_reduce import local_tensor, sum_replicated_gradients
from ..planner.layout import balanced, by_owner


@dataclass
class Parallel:
    cp_rank: int = 0
    cp_world: int = 1
    group: dist.ProcessGroup | None = None
    dp_rank: int = 0
    dp_world: int = 1
    dp_mesh: object = None
    sharded: bool = False
    expert_parameters: set[str] = field(default_factory=set)
    full_shard_mesh: object = None

    @classmethod
    def setup(cls, cfg: Experiment) -> "Parallel":
        world = int(os.environ.get("WORLD_SIZE", 1))
        if cfg.device == "cuda":
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        if world % cfg.cp or world % cfg.ep:
            raise ValueError("torchrun world must be divisible by CP and EP")
        if world == 1:
            return cls()
        if not dist.is_initialized():
            dist.init_process_group("nccl" if cfg.device == "cuda" else "gloo")
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh(cfg.device, (world // cfg.cp, cfg.cp), mesh_dim_names=("dp", "cp"))
        return cls(
            mesh["cp"].get_local_rank(),
            cfg.cp,
            mesh["cp"].get_group(),
            mesh["dp"].get_local_rank(),
            world // cfg.cp,
            mesh["dp"],
            cfg.fsdp,
        )

    def prepare(self, model: nn.Module, cfg: Experiment) -> nn.Module:
        model.activation_checkpointing = cfg.activation_checkpointing
        if cfg.parallel_hook:
            module, name = cfg.parallel_hook.split(":")
            model = getattr(importlib.import_module(module), name)(model, cfg, self)
        if cfg.ep > 1:
            self.expert_parameters = {
                n for n, _ in model.named_parameters() if ".mlp.experts." in n
            }
        if cfg.fsdp and self.dp_world > 1:
            from torch.distributed.fsdp import fully_shard

            # The parent wraps embeddings, output projection and an optional value head.
            backbone = model.model.model if isinstance(model, ControlledSharedKV) else model.core
            for layer in backbone.layers:
                if isinstance(model, ControlledSharedKV):
                    # Controlled readers call projections and the MLP directly.
                    for module in [*layer.self_attn.children(), layer.mlp]:
                        if any(True for _ in module.parameters()):
                            fully_shard(module, mesh=self.dp_mesh)
                else:
                    fully_shard(layer, mesh=self.dp_mesh)
            fully_shard(model, mesh=self.dp_mesh, reshard_after_forward=False)
        else:
            model = model.to(cfg.device)
        return model

    def denominator(self, count: int, device: torch.device) -> float:
        if self.dp_world == 1:
            return count
        tokens = torch.tensor(float(count), device=device)
        dist.all_reduce(tokens, group=self.dp_mesh.get_group())
        return tokens.item() / self.dp_world

    def mean_metrics(self, parts: Tensor) -> Tensor:
        totals = parts.detach().clone()
        if self.cp_world > 1:
            dist.all_reduce(totals, group=self.group)
        if self.dp_world > 1:
            dist.all_reduce(totals, group=self.dp_mesh.get_group())
            totals.div_(self.dp_world)
        return totals

    def reduce_gradients(self, model: nn.Module) -> None:
        if self.full_shard_mesh is not None:
            # WORLD-sharded weights require the CP-scaled loss. Experts are
            # reduced over DP only, so remove that scale on their local shards.
            experts = [
                local_tensor(param.grad)
                for name, param in model.named_parameters()
                if name in self.expert_parameters and param.grad is not None
            ]
            if experts:
                torch._foreach_div_(experts, self.cp_world)
            return
        for group, world, divisor in [
            (self.group, self.cp_world, 1),
            (
                self.dp_mesh.get_group() if self.dp_mesh is not None else None,
                1 if self.sharded else self.dp_world,
                self.dp_world,
            ),
        ]:
            if world == 1:
                continue
            params = [
                p
                for name, p in model.named_parameters()
                if p.requires_grad and not (group is self.group and name in self.expert_parameters)
            ]
            sum_replicated_gradients(params, group, divisor)


def load_model(cfg: Experiment, family: str) -> nn.Module:
    from transformers import AutoModelForCausalLM

    kwargs = dict(local_files_only=True, dtype=getattr(torch, cfg.dtype))
    if cfg.model == "phi4":
        net = AutoModelForCausalLM.from_pretrained(cfg.checkpoint, trust_remote_code=True, **kwargs)
        result = Phi4Adapter(net.model)
        result.lm_head = net.lm_head
    elif cfg.model == "gemma4":
        from transformers import Gemma4ForConditionalGeneration

        net = Gemma4ForConditionalGeneration.from_pretrained(cfg.checkpoint, **kwargs)
        result = Gemma4Adapter(net.model.language_model)
        cap = net.config.get_text_config().final_logit_softcapping
        result.lm_head = SoftcapHead(net.lm_head, cap) if cap is not None else net.lm_head
    else:
        net = AutoModelForCausalLM.from_pretrained(cfg.checkpoint, **kwargs)
        adapter = Glm4MoeAdapter if cfg.model == "glm4_moe" else Qwen3Adapter
        result = adapter(net, family)
    return result


ModelFactory = Callable[[Experiment, str], nn.Module]


def batches(rows: list[dict], size: int, steps: int, p: Parallel) -> Iterator[list[dict]]:
    if len(rows) < size:
        raise ValueError("not enough records for one group")
    for step in range(steps):
        start = (step * p.dp_world + p.dp_rank) * size
        yield [rows[(start + i) % len(rows)] for i in range(size)]


@dataclass
class Packed:
    ids: Tensor
    gold: Tensor
    offsets: tuple[int, ...]
    targets: tuple[int, ...]
    samples: list[dict]

    @classmethod
    def build(cls, samples: list[dict], device: str) -> "Packed":
        ids = []
        gold = []
        targets = []
        offsets = [0]
        for row in samples:
            tokens = row["input_ids"]
            labels = row["labels"]
            if not tokens or len(tokens) != len(labels):
                raise ValueError("each sample needs aligned tokens and labels")
            for i, label in enumerate(labels[1:]):
                if label != -100:
                    targets.append(len(ids) + i)
                    gold.append(label)
            ids.extend(tokens)
            offsets.append(len(ids))
        if not gold:
            raise ValueError("packed batch has no supervised prediction")
        return cls(
            torch.tensor(ids, device=device),
            torch.tensor(gold, device=device),
            tuple(offsets),
            tuple(targets),
            samples,
        )

    def field(self, name: str) -> Tensor:
        vals = []
        for sample in self.samples:
            x = sample[name]
            if len(x) != len(sample["labels"]):
                raise ValueError(f"{name} must align with token labels")
            vals.extend(v for v, y in zip(x[1:], sample["labels"][1:], strict=True) if y != -100)
        return torch.tensor(vals, device=self.ids.device, dtype=torch.float32)

    def indices(self, p: Parallel, balance: bool) -> Tensor:
        layout = (
            balanced(self.targets, p.cp_world)
            if balance
            else by_owner(self.targets, (len(self.ids) + p.cp_world - 1) // p.cp_world, p.cp_world)
        )
        entries = {r: i for i, r in enumerate(self.targets)}
        return self.ids.new_tensor([entries[r] for r in layout.parts[p.cp_rank]])


def strategy(arm: str, replay: str) -> tuple[str, int | None, bool]:
    mode = arm if arm in {"suffix", "full"} else ("exact" if replay == "exact" else "replay")
    return mode, (int(replay[1:]) if mode == "replay" else None), arm == "balanced"


def hidden_rows(
    model: nn.Module, batch: Packed, arm: str, replay: str, p: Parallel, prefix: int = 0
) -> tuple[Tensor, nn.Module, Tensor]:
    mode, radius, balance = strategy(arm, replay)
    args = (batch.ids, batch.offsets, batch.targets)
    if isinstance(model, ControlledSharedKV):
        h = model(
            *args,
            mode=mode,
            replay_radius=radius,
            balance=balance,
            cp_rank=p.cp_rank,
            cp_world=p.cp_world,
            cp_group=p.group,
            return_hidden=True,
            prefix_length=prefix,
        )
        head = model.model.lm_head
    else:
        if prefix or p.cp_world != 1:
            raise ValueError("native adapter requires independent CP=1 trajectories")
        h = model(*args, mode=mode)
        head = model.lm_head
    return h, head, batch.indices(p, balance)


def emit(cfg: Experiment, record: dict) -> None:
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    path = Path(cfg.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as out:
        out.write(json.dumps(record, allow_nan=False) + "\n")

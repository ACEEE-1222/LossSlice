"""Typed settings for the packaged Shared-KV CPU reference experiments."""

import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from .planner.schedule_2d import Arm


@dataclass
class HySparse2Config:
    reader_sources: list[int]
    writeback_radius: int


@dataclass
class DeepSeekV41Config:
    global_sources: int
    sliding_window: int
    replay_radii: list[int]


@dataclass
class ModelsConfig:
    hysparse2: HySparse2Config
    deepseek_v41: DeepSeekV41Config


@dataclass
class PlannerConfig:
    context_ranks: list[int]
    group_sizes: list[int]
    arms: list[Arm]


@dataclass
class ReferenceConfig:
    models: ModelsConfig
    planner: PlannerConfig


def load_config(path: str | Path | None = None) -> ReferenceConfig:
    """Load reference.yaml from the package, or a caller-supplied YAML file."""
    import yaml

    source = (
        files("lossslice").joinpath("configs", "reference.yaml") if path is None else Path(path)
    )
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    models = raw["models"]
    return ReferenceConfig(
        models=ModelsConfig(
            hysparse2=HySparse2Config(**models["hysparse2"]),
            deepseek_v41=DeepSeekV41Config(**models["deepseek_v41"]),
        ),
        planner=PlannerConfig(**raw["planner"]),
    )


@dataclass(frozen=True)
class Experiment:
    """A reproducible arm matrix, using pre-tokenized JSON records and a local checkpoint."""

    task: str
    model: str
    checkpoint: str
    data: str
    output: str
    families: list[str]
    arms: list[str]
    replay: list[str]
    steps: int
    device: str = "cpu"
    dtype: str = "float32"
    lr: float = 1e-5
    seed: int = 26
    chunk: int = 128
    max_tokens: int = 32768
    group_size: int = 1
    prefix: int = 0
    epochs: int = 1
    reuse_epochs: list[int] | None = None
    exact_reference: bool = False
    activation_checkpointing: bool = False
    grad_clip: float = 1.0
    clip: float = 0.2
    beta: float = 0.02
    cp: int = 1
    fsdp: bool = False
    ep: int = 1
    parallel_hook: str = ""
    costs: list[float] | None = None
    value_clip: float = 0.2

    def __post_init__(self) -> None:
        from typing import get_type_hints

        for name, typ in get_type_hints(type(self)).items():
            item = getattr(self, name)
            if name == "reuse_epochs":
                if item is not None and (
                    type(item) is not list
                    or not item
                    or any(type(e) is not int or e not in (1, 2, 4) for e in item)
                    or len(set(item)) != len(item)
                ):
                    raise ValueError("reuse_epochs expects distinct values from 1, 2, 4")
            elif name == "costs":
                if item is not None and (
                    type(item) is not list
                    or len(item) != 4
                    or any(type(x) not in (float, int) or x < 0 for x in item)
                ):
                    raise ValueError("costs needs four nonnegative measured coefficients")
            elif typ == list[str]:
                if type(item) is not list or not item or any(type(x) is not str for x in item):
                    raise ValueError(f"{name} must be a nonempty list of strings")
            elif typ is float:
                if type(item) not in (int, float):
                    raise ValueError(f"{name} must be numeric")
            elif type(item) is not typ:
                raise ValueError(f"invalid type for {name}")
        choices = [
            (self.families, {"hysparse2", "deepseek_v41"}),
            (self.arms, {"full", "suffix", "unbalanced", "balanced", "auto"}),
            (self.replay, {"exact", "b0", "b128", "b256"}),
        ]
        if any(set(values) - valid or len(values) != len(set(values)) for values, valid in choices):
            raise ValueError("invalid or duplicate arm, family or replay setting")
        if self.task not in {"sft", "grpo", "ppo"} or self.epochs not in {1, 2, 4}:
            raise ValueError("invalid objective or number of policy updates")
        if self.model not in {"qwen3", "qwen3_moe", "glm4_moe", "gemma4", "phi4"}:
            raise ValueError("unknown model")
        if self.device not in {"cpu", "cuda"} or self.dtype not in {"float32", "bfloat16"}:
            raise ValueError("unsupported device or precision")
        if (
            min(self.max_tokens, self.steps, self.chunk, self.group_size, self.cp, self.ep) < 1
            or self.lr <= 0
        ):
            raise ValueError("training sizes and learning rate must be positive")
        if not (0 < self.clip < 1 and self.beta >= 0 and self.prefix >= 0 and self.value_clip > 0):
            raise ValueError("invalid policy coefficients")
        if "auto" in self.arms and (self.task == "sft" or self.costs is None):
            raise ValueError("auto requires an RL task and calibrated scheduler costs")
        if self.model in {"gemma4", "phi4"} and (self.cp != 1 or self.families != ["hysparse2"]):
            raise ValueError("native read-only backbones currently use CP=1")
        if self.ep > 1 and not self.parallel_hook:
            raise ValueError("EP needs a compatible expert sharding hook")


def load_experiment(path: str | Path) -> Experiment:
    import yaml

    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("checkpoint", "data", "output"):
        if isinstance(settings.get(key), str):
            value = settings[key].replace("${LOSSLICE_ROOT}", os.environ.get("LOSSLICE_ROOT", "."))
            settings[key] = os.path.expandvars(value)
    return Experiment(**settings)

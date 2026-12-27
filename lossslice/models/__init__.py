"""Shared-KV adapter contract and CPU reference models."""

from .adapter import BoundaryState, SharedKVAdapter, execute
from .deepseek_v41 import DeepSeekV41Reference
from .gemma4 import Gemma4Adapter
from .glm4_moe import Glm4MoeAdapter
from .hysparse2 import HySparse2Reference
from .phi4 import Phi4Adapter
from .qwen3 import Qwen3Adapter

__all__ = [
    "BoundaryState",
    "DeepSeekV41Reference",
    "Gemma4Adapter",
    "Glm4MoeAdapter",
    "HySparse2Reference",
    "Phi4Adapter",
    "Qwen3Adapter",
    "SharedKVAdapter",
    "execute",
]

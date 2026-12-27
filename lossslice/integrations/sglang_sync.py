"""Observe and release learner memory before SGLang restores its weights."""

import gc
import json
import os
from collections import Counter
from itertools import chain

import torch
from sglang.srt.weight_sync.utils import update_weights as sgl_update_weights
from verl.workers.rollout.base import _ROLLOUT_REGISTRY
from verl.workers.rollout.sglang_rollout.sglang_rollout import ServerAdapter

from .gemma_row_sync import ROW_LOADER, ROW_MARKER


def active_memory_sources():
    sources = Counter()
    for segment in torch.cuda.memory_snapshot(include_traces=False):
        if segment["device"] != torch.cuda.current_device():
            continue
        for block in segment["blocks"]:
            if block["state"] != "active_allocated":
                continue
            frames = block.get("frames", [])
            owner = "unknown"
            for f in frames:
                file = f["filename"]
                if not file.startswith("<") and "/torch/" not in file:
                    owner = f"{os.path.basename(file)}:{f['line']}:{f['name']}"
                    break
            sources[owner] += block["size"]
    return sources.most_common(12)


class BoundedServerAdapter(ServerAdapter):
    async def resume(self, tags: list[str]):
        if "weights" in tags:
            self.clear_before_resume()
        await super().resume(tags)
        if "weights" in tags and os.environ.get("LOSSSLICE_SYNC_MEMORY_TRACE") == "1":
            self.trace_point("after_resume")

    async def update_weights(
        self, weights, global_steps=None, wire_format="named_tensors", **kwargs
    ):
        if os.environ.get("LOSSSLICE_SYNC_CHUNK_ROWS") != "1":
            await super().update_weights(weights, global_steps, wire_format, **kwargs)
            return
        if wire_format != "named_tensors" or self.config.tensor_model_parallel_size != 1:
            raise ValueError("row sync requires colocated TP=1 named weights")
        await self._init_server_adapter()
        if self._engine is None:
            raise RuntimeError("the TP=1 row-sync receiver is unavailable")
        for name, tensor in weights:
            if ROW_MARKER not in name:
                ordinary = chain(((name, tensor),), weights)
                await super().update_weights(ordinary, global_steps, wire_format, **kwargs)
                return
            result = await sgl_update_weights(
                engine=self._engine,
                params_batch=[(name, tensor)],
                device_mesh_key="infer_tp",
                device_mesh=self.device_mesh,
                load_format=ROW_LOADER,
            )
            if result is not None and not result["success"]:
                raise RuntimeError(f"SGLang rejected the row update: {result.get('message')}")
            del tensor
        raise ValueError("the Gemma rollout received no ordinary weights")

    def clear_before_resume(self):
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        reserved_before = torch.cuda.memory_reserved()
        diagnostic = os.environ.get("LOSSSLICE_SYNC_MEMORY_TRACE") == "1"
        if diagnostic and not getattr(self, "_memory_tracing", False):
            torch.cuda.memory._record_memory_history(
                enabled="state", context="state", stacks="python", max_entries=4_096
            )
            self._memory_tracing = True
        gc.collect()
        after_gc = torch.cuda.memory_allocated()
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        report = {
            "pid": os.getpid(),
            "device": torch.cuda.current_device(),
            "before_allocated": allocated_before,
            "before_reserved": reserved_before,
            "after_gc_allocated": after_gc,
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "free": free,
            "total": total,
            "active_sources": active_memory_sources() if diagnostic else [],
        }
        print("LOSSSLICE_SYNC_MEMORY " + json.dumps(report), flush=True)

    def trace_point(self, tag: str):
        torch.cuda.synchronize()
        free, _ = torch.cuda.mem_get_info()
        data = {
            "pid": os.getpid(),
            "tag": tag,
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "free": free,
        }
        print("LOSSSLICE_SYNC_POINT " + json.dumps(data), flush=True)


def register_bounded_sglang() -> None:
    _ROLLOUT_REGISTRY[("sglang", "async")] = f"{__name__}.BoundedServerAdapter"

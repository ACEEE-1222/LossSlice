"""Optional veRL 0.10 FSDP2 integration for Gemma packed text rollouts.

Select this module through model.external_lib and set VERL_ENGINE_VENDOR to
"lossslice" when choosing the registered language-model engine.
"""

import os
from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from transformers import Gemma4ForConditionalGeneration
from verl.utils import tensordict_utils
from verl.utils.device import get_device_id
from verl.utils.model import convert_weight_keys, get_hf_auto_model_class
from verl.utils.torch_functional import calculate_sum_pi_squared_from_logits, logprobs_from_logits
from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import (
    FSDPEngineWithLMHead,
    _scale_logits_by_temperature,
)

from ..models.gemma4 import Gemma4Adapter
from ..planner.dependency import Mode
from .gemma_row_sync import ROW_MARKER, ROW_WEIGHTS, gather_rows, gather_rows_to_cpu
from .rollout import TextRollout, align_rollout
from .rollout_weights import GEMMA_PLE_WEIGHT, gather_bf16

PROJECTION_TILE_ROWS = 512


def _rollout_weight_tensor(tensor: Tensor) -> Tensor:
    # The native bucket sender clones views so it does not retain or send extra backing storage.
    # A view covering its whole contiguous storage already has the exact IPC payload.
    if (
        tensor._base is not None
        and tensor.is_contiguous()
        and tensor.storage_offset() == 0
        and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    ):
        return tensor.detach()
    return tensor


class PackedGemma4(Gemma4ForConditionalGeneration):
    """Retain the HF checkpoint and parameter names while slicing native text readers."""

    def forward(
        self,
        *args,
        lossslice_rollout: TextRollout | None = None,
        lossslice_mode: Mode = "exact",
        lossslice_temperature: Tensor | None = None,
        lossslice_score: Callable[[Tensor, Tensor, Tensor], dict[str, Tensor]] | None = None,
        **kwargs,
    ):
        if lossslice_rollout is None:
            return super().forward(*args, **kwargs)
        if lossslice_temperature is None or lossslice_score is None:
            raise ValueError("packed Gemma requires temperatures and a per-action scorer")
        if isinstance(self.lm_head, FSDPModule):
            raise ValueError("the tied projection must be owned by the root FSDP2 module")
        ids = kwargs.pop("input_ids")
        text = self.model.language_model
        adapter = Gemma4Adapter(
            text,
            activation_checkpointing=self.training,
            offload_checkpoint_inputs=os.environ.get("LOSSSLICE_CHECKPOINT_INPUT_OFFLOAD") == "1",
            trim_layer_cache=os.environ.get("LOSSSLICE_TRIM_LAYER_CACHE") == "1",
        )
        hidden = adapter(
            ids[0], lossslice_rollout.offsets, lossslice_rollout.query_rows, mode=lossslice_mode
        )
        cap = text.config.final_logit_softcapping

        def project_and_score(rows: Tensor, targets: Tensor, temperatures: Tensor):
            logits = self.lm_head(rows)
            if cap is not None:
                logits = (logits / cap).tanh() * cap
            return lossslice_score(logits, targets, temperatures)

        def score_tile(rows: Tensor, targets: Tensor, temperatures: Tensor):
            if torch.is_grad_enabled():
                # Keep only per-action values; vocabulary intermediates are recomputed in backward.
                return checkpoint(
                    project_and_score, rows, targets, temperatures, use_reentrant=False
                )
            return project_and_score(rows, targets, temperatures)

        tiles = [
            score_tile(rows, targets, temperatures)
            for rows, targets, temperatures in zip(
                hidden.split(PROJECTION_TILE_ROWS),
                lossslice_rollout.gold.split(PROJECTION_TILE_ROWS),
                lossslice_temperature.split(PROJECTION_TILE_ROWS),
                strict=True,
            )
        ]
        return {key: torch.cat([tile[key] for tile in tiles]) for key in tiles[0]}


@EngineRegistry.register(
    model_type="language_model", backend="fsdp2", device="cuda", vendor="lossslice"
)
class LossSliceFSDP2(FSDPEngineWithLMHead):
    """Use veRL's extension registry without replacing stock engine methods."""

    def forward_step(self, micro_batch, loss_function, forward_only):
        if not forward_only and os.environ.get("LOSSSLICE_TRIM_LEARNER_CACHE") == "1":
            cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if cached >= 8 * 1024**3:
                # Release unused segments between native microbatches. FSDP weights,
                # activations and gradient accumulation remain managed by veRL.
                torch.cuda.empty_cache()
        return super().forward_step(micro_batch, loss_function, forward_only)

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        if self._bf16_gather_enabled() and not layered_summon:
            return self._gemma_weight_payload(), None
        weights, peft_config = super().get_per_tensor_param(
            layered_summon=layered_summon, base_sync_done=base_sync_done, **kwargs
        )
        return ((name, _rollout_weight_tensor(tensor)) for name, tensor in weights), peft_config

    def _bf16_gather_enabled(self):
        return (
            os.environ.get("LOSSSLICE_GEMMA_BF16_SYNC") == "1"
            and not self._is_lora
            and self._rollout_weight_quantizer is None
        )

    def _gemma_weight_payload(self, *, export=False):
        torch.cuda.empty_cache()
        model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        params = convert_weight_keys(self.module.state_dict(), model)
        device = get_device_id()
        if os.environ.get("LOSSSLICE_SYNC_CHUNK_ROWS") == "1":
            for name in ROW_WEIGHTS:
                embedding = params.pop(name)
                if export:
                    yield name, gather_rows_to_cpu(embedding, device)
                else:
                    for offset, tile in gather_rows(embedding, device):
                        yield name + ROW_MARKER + str(offset), tile
                        del tile
        for name, parameter in params.items():
            # Gemma's per-layer embedding is BF16 in both SGLang and the HF export.
            if name == GEMMA_PLE_WEIGHT:
                tensor = gather_bf16(parameter, device)
            elif isinstance(parameter, DTensor):
                tensor = parameter.to(device, non_blocking=True).full_tensor()
            else:
                tensor = parameter
            yield name, _rollout_weight_tensor(tensor)
            del tensor

    def _get_hf_export_per_tensor_param(self):
        if (
            self._bf16_gather_enabled()
            and self.checkpoint_manager.hf_export_dtype == torch.bfloat16
        ):
            return self._gemma_weight_payload(export=True), None
        return super()._get_hf_export_per_tensor_param()

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        manager = self.checkpoint_manager
        contents = manager.checkpoint_save_contents
        if os.environ.get("LOSSSLICE_GRPO_ROLLING") == "1" and global_step % 16:
            manager.checkpoint_save_contents = [kind for kind in contents if kind != "hf_model"]
        try:
            return super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)
        finally:
            manager.checkpoint_save_contents = contents

    def _build_module(self):
        if os.environ.get("LOSSSLICE_SYNC_BOUNDED") == "1":
            from .sglang_sync import register_bounded_sglang

            register_bounded_sglang()
        config = self.model_config.hf_config
        if config.model_type != "gemma4":
            raise ValueError("the LossSlice veRL recipe requires an original Gemma 4 text model")
        if self.use_ulysses_sp or self.model_config.use_fused_kernels:
            raise ValueError("packed Gemma uses CP=1 and the native vocabulary projection")
        auto_model = get_hf_auto_model_class(hf_config=config)
        auto_model.register(type(config), PackedGemma4, exist_ok=True)
        result = super()._build_module()
        if not isinstance(result, PackedGemma4):
            raise RuntimeError("the HF model factory did not load the registered LossSlice model")
        return result

    def prepare_model_inputs(self, micro_batch):
        inputs, state = super().prepare_model_inputs(micro_batch)
        mode = tensordict_utils.get_non_tensor_data(
            micro_batch, "lossslice_gate_arm", default=os.environ.get("LOSSSLICE_VERL_ARM", "full")
        )
        if mode not in {"full", "suffix", "exact"}:
            raise ValueError(f"unsupported Gemma slicing mode: {mode}")
        if self.use_ulysses_sp or state.get("pad_size", 0):
            raise ValueError("packed Gemma requires native unpadded CP=1 inputs")
        unknown = set(inputs) - {
            "input_ids",
            "attention_mask",
            "position_ids",
            "cu_seqlens",
            "cu_seqlens_cpu",
        }
        for key in unknown:
            value = inputs[key]
            empty = value is None or (
                isinstance(value, Tensor)
                and (
                    not value.numel()
                    or (key in {"mm_token_type_ids", "token_type_ids"} and not value.any())
                )
            )
            if not empty:
                raise ValueError(f"the text-only learner received {key}")
        rollout = align_rollout(micro_batch["input_ids"], micro_batch["loss_mask"])
        gold = state["input_ids_rmpad_rolled"].index_select(0, rollout.destination)
        if not torch.equal(gold, rollout.gold):
            raise ValueError("rollout targets disagree with the stock veRL next-token shift")
        if "cu_seqlens" in inputs and tuple(inputs["cu_seqlens"].tolist()) != rollout.offsets:
            raise ValueError("rollout offsets disagree with the stock veRL packed boundaries")
        if tensordict_utils.get_non_tensor_data(
            micro_batch, "distillation_use_topk", default=False
        ):
            raise ValueError("the Gemma sparse learner expects policy log-probabilities")
        score = partial(
            self._score_rollout_tile,
            is_unit_temperature=state["temperature_is_one"],
            entropy=tensordict_utils.get_non_tensor_data(
                micro_batch, "calculate_entropy", default=False
            ),
            sum_sq=tensordict_utils.get_non_tensor_data(
                micro_batch, "calculate_sum_pi_squared", default=False
            ),
        )
        state["lossslice_rollout"] = rollout
        return {
            "input_ids": micro_batch["input_ids"].values()[None],
            "lossslice_rollout": rollout,
            "lossslice_mode": mode,
            "lossslice_temperature": state["temperature_rmpad"][rollout.destination, None],
            "lossslice_score": score,
        }, state

    def _score_rollout_tile(
        self, logits, gold, temperatures, *, is_unit_temperature, entropy, sum_sq
    ):
        scores = _scale_logits_by_temperature(
            logits, temperatures, is_unit_temperature=is_unit_temperature
        )
        result = {}
        if entropy:
            result["entropy"] = self.compute_entropy_from_logits(scores)
        if sum_sq:
            result["sum_pi_squared"] = calculate_sum_pi_squared_from_logits(scores)
        result["log_probs"] = logprobs_from_logits(
            logits=scores, labels=gold, inplace_backward=not (entropy or sum_sq)
        )
        return result

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        rollout = output_args.get("lossslice_rollout")
        if rollout is None:
            return super().prepare_model_outputs(
                output,
                output_args,
                micro_batch,
                logits_processor_func,
            )
        ids = micro_batch["input_ids"]

        def restore(values: Tensor) -> Tensor:
            dense = values.new_zeros(ids.values().numel()).index_copy(
                0,
                rollout.destination,
                values,
            )
            return torch.nested.nested_tensor_from_jagged(dense, ids.offsets())

        return {key: restore(values) for key, values in output.items()}

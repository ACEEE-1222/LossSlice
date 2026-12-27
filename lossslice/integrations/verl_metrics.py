"""Record end-to-end timing from an opt-in veRL trainer subclass."""

import json
import os
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

from verl.trainer.ppo.v1 import PPOTrainerColocateAsync, register_trainer, trainer_base

from ..trainers.pack_plan import file_sha
from ..trainers.telemetry import append_jsonl, git_identity, write_json
from .grpo_resume import restore_clock, rotate_native_checkpoint


def prepared_identity(prepared: Path) -> dict:
    files = ("train.parquet", "dev.parquet", "tools.yaml", "agent.yaml")
    return {name: file_sha(prepared / name) for name in files}


@register_trainer("lossslice_colocate_async")
class MeasuredTrainer(PPOTrainerColocateAsync):
    """Export policy, tool, and judge timing through the registered trainer."""

    def fit(self, agent_loop_manager):
        self._metrics_path = Path(os.environ["LOSSSLICE_RL_METRICS"])
        source = Path(self.config.actor_rollout_ref.model.path)
        source_manifest = source / "export_manifest.json"
        prepared = os.environ.get("OPENRESEARCHER_PREPARED")
        trainer = self.config.trainer
        self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
        run = self._metrics_path.parent
        manifest_file = run / "run_manifest.json"
        manifest = {
            **git_identity(),
            "arm": os.environ.get("LOSSSLICE_VERL_ARM", "full"),
            "trainer_mode": trainer.v1.trainer_mode,
            "planned_steps": trainer.total_training_steps,
            "save_interval": trainer.save_freq,
            "model_path": str(source),
            "source_export_manifest_sha256": (
                file_sha(source_manifest) if source_manifest.is_file() else None
            ),
            "prepared_assets_sha256": prepared_identity(Path(prepared)) if prepared else None,
            "clock_scope": "veRL fit start through completed step metrics",
        }
        if os.environ.get("LOSSSLICE_RESUMABLE_GRPO") == "1":
            raw_step = os.environ.get("LOSSSLICE_RESUME_STEP")
            resumed_from = int(raw_step) if raw_step else None
            manifest["clock_scope"] = "first veRL fit through completed step, including restarts"
            if resumed_from is not None:
                previous = json.loads(manifest_file.read_text())
                if self.global_steps != resumed_from or previous != manifest:
                    raise ValueError("restored checkpoint step or training identity differs")
            elif manifest_file.exists():
                raise ValueError("refusing to overwrite an existing training manifest")
            self._fit_started_at = restore_clock(run, resumed_from)
            if resumed_from is None:
                write_json(manifest_file, manifest)
        else:
            write_json(manifest_file, manifest)
            self._fit_started_at = perf_counter()
        return super().fit(agent_loop_manager)

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        result = super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        fetched = trainer_base.tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["prompts", "response_mask", "rm_scores", "extra_fields", "num_turns"],
        )
        selected = [i for i, tag in enumerate(batch.tags) if not tag.get("is_padding", False)]
        extras = list(fetched["extra_fields"])
        masks = fetched["response_mask"].unbind()
        prompts = fetched["prompts"].unbind()
        scores = fetched["rm_scores"].unbind()
        turns = [int(turn) for turn in fetched["num_turns"]]
        active = sum(int(masks[i].sum().item()) for i in selected)
        total = sum(prompts[i].numel() + masks[i].numel() for i in selected)
        rollouts = [extras[i]["lossslice_rollout_time"] for i in selected]
        judge = [float(extras[i]["reward_extra_info"]["judge_elapsed_s"]) for i in selected]
        rewards = [float(scores[i].sum().item()) for i in selected]
        values = {
            "step": int(global_steps),
            "epoch": int(epoch) if epoch is not None else None,
            "t_rollout_gen_s": max(x["generate_sequences"] for x in rollouts),
            "t_tool_exec_s": max(x["tool_calls"] for x in rollouts),
            "t_reward_judge_s": max(judge),
            "t_old_logprob_s": float(timing_raw["old_log_prob"]),
            "t_ref_logprob_s": float(timing_raw["ref"]),
            "t_learner_update_s": float(timing_raw["update_actor"]),
            "t_weight_sync_s": float(timing_raw["update_weights"]),
            "t_iter_total_s": float(timing_raw["step"]),
            "t_sample_wait_s": float(timing_raw["gen"]),
            "t_checkpoint_save_s": float(timing_raw.get("save_checkpoint", 0.0)),
            "t_online_validation_s": float(timing_raw.get("testing", 0.0)),
            "mean_turns": mean(turns[i] for i in selected),
            "mean_prompt_tokens": mean(prompts[i].numel() for i in selected),
            "mean_resp_tokens": mean(masks[i].numel() for i in selected),
            "reward_mean": mean(rewards),
            "reward_std": pstdev(rewards),
            "active_token_ratio": active / total,
            "n_responses": len(selected),
            "kl_to_ref": float(metrics["actor/kl_loss"]) if "actor/kl_loss" in metrics else None,
            "rollout_timing_definition": "max request duration per phase; phases can overlap",
        }
        values["cumulative_wall_s"] = perf_counter() - self._fit_started_at
        append_jsonl(self._metrics_path, values)
        if os.environ.get("LOSSSLICE_GRPO_ROLLING") == "1" and values["t_checkpoint_save_s"] > 0:
            trainer = self.config.trainer
            rotate_native_checkpoint(
                Path(trainer.default_local_dir),
                int(global_steps),
                trainer.n_gpus_per_node,
                interval=trainer.save_freq,
            )
        return result

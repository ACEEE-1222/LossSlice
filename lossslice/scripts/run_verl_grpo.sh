#!/usr/bin/env bash
set -euo pipefail
: "${LOSSLICE_ROOT:?Set LOSSLICE_ROOT to the model and data directory}"
source_root="$(cd "$(dirname "$0")/../.." && pwd)"
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false RAY_USAGE_STATS_ENABLED=0
export OPENRESEARCHER_SEARCH="${OPENRESEARCHER_SEARCH:-http://127.0.0.1:31435}"
export OPENRESEARCHER_JUDGE="${OPENRESEARCHER_JUDGE:-http://127.0.0.1:31439/v1/chat/completions}"
export OPENRESEARCHER_JUDGE_TIMEOUT_S="${OPENRESEARCHER_JUDGE_TIMEOUT_S:-120}"
export OPENRESEARCHER_GRADER="${OPENRESEARCHER_GRADER:-$LOSSLICE_ROOT/grader/scripts_evaluation/evaluate_run.py}"
export LOSSSLICE_VERL_ARM="${LOSSSLICE_VERL_ARM:-full}"
export LOSSSLICE_RL_METRICS="${LOSSSLICE_RL_METRICS:-$LOSSLICE_ROOT/outputs/$LOSSSLICE_VERL_ARM/rl_iter_metrics.jsonl}"
export VERL_ENGINE_VENDOR=lossslice
export OPENRESEARCHER_TOOLS_MODULE="${OPENRESEARCHER_TOOLS_MODULE:-browser}"

case "$LOSSSLICE_VERL_ARM" in
  full|suffix|exact) ;;
  *) exit 2 ;;
esac

model=actor_rollout_ref.model
actor=actor_rollout_ref.actor
rollout=actor_rollout_ref.rollout
export OPENRESEARCHER_PREPARED="${OPENRESEARCHER_PREPARED:-$LOSSLICE_ROOT/prepared}"
data_path="$OPENRESEARCHER_PREPARED"

exec python -u -m lossslice.integrations.verl_recipe \
  algorithm.adv_estimator=grpo \
  "${model}.path=${LOSSSLICE_SFT_FULL_CHECKPOINT:-$LOSSLICE_ROOT/weights}" \
  "${model}.external_lib=lossslice.integrations.verl" \
  "${model}.use_remove_padding=True" \
  "${model}.use_fused_kernels=False" \
  "+${model}.override_config.attn_implementation=sdpa" \
  "${model}.enable_gradient_checkpointing=True" \
  "${actor}.strategy=fsdp2" \
  actor_rollout_ref.ref.strategy=fsdp2 \
  "${actor}.optim.lr=1e-6" \
  "${actor}.optim.lr_scheduler_type=constant" \
  "${actor}.clip_ratio_low=0.20" "${actor}.clip_ratio_high=0.28" \
  "${actor}.ppo_epochs=1" "${actor}.ppo_mini_batch_size=2" \
  "${actor}.ppo_micro_batch_size_per_gpu=1" \
  "${actor}.use_dynamic_bsz=True" "${actor}.ppo_max_token_len_per_gpu=36864" \
  "${actor}.loss_agg_mode=token-mean" "${actor}.entropy_coeff=0.0" \
  "${actor}.use_kl_loss=True" "${actor}.kl_loss_coef=0.0" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  "${rollout}.log_prob_micro_batch_size_per_gpu=1" \
  "${rollout}.name=sglang" "${rollout}.mode=async" \
  "+${rollout}.engine_kwargs.sglang.attention_backend=triton" \
  "${rollout}.n=8" "${rollout}.temperature=0.7" \
  "${rollout}.tensor_model_parallel_size=1" \
  "${rollout}.gpu_memory_utilization=0.4" \
  "${rollout}.max_model_len=36864" "${rollout}.max_num_batched_tokens=40960" \
  "${rollout}.multi_turn.enable=True" \
  "${rollout}.multi_turn.format=lossslice_gemma_browser" \
  "${rollout}.multi_turn.tool_config_path=$data_path/tools.yaml" \
  "${rollout}.multi_turn.max_parallel_calls=1" \
  "${rollout}.multi_turn.max_assistant_turns=24" \
  "${rollout}.multi_turn.max_tool_response_length=16384" \
  "${rollout}.multi_turn.tokenization_sanity_check_mode=strict" \
  "${rollout}.agent.default_agent_loop=openresearcher" \
  "${rollout}.agent.agent_loop_config_path=$data_path/agent.yaml" \
  "${rollout}.agent.num_workers=8" \
  "data.train_files=$data_path/train.parquet" "data.val_files=$data_path/dev.parquet" \
  "data.tool_config_path=$data_path/tools.yaml" \
  data.train_batch_size=16 data.max_prompt_length=4096 data.max_response_length=32768 \
  data.seed=20261205 data.dataloader_num_workers=0 \
  reward.custom_reward_function.path="${LOSSSLICE_SOURCE_ROOT:-$source_root}/lossslice/eval/openresearcher_reward.py" \
  reward.custom_reward_function.name=reward \
  trainer.v1.trainer_mode=lossslice_colocate_async \
  trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.total_training_steps=64 \
  trainer.total_epochs=2 trainer.val_before_train=True trainer.test_freq=16 trainer.save_freq=16 \
  trainer.resume_mode=disable trainer.logger='[console]' \
  trainer.project_name=lossslice trainer.experiment_name="openresearcher-${LOSSSLICE_VERL_ARM}" \
  "+ray_kwargs.ray_init.include_dashboard=False" "$@"

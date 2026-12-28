# Reproducing the experiments

Run commands from the repository root after `python -m pip install -e '.[test]'`. The training commands assume Linux, a CUDA-enabled PyTorch build with NCCL and locally available checkpoints. Use a separate environment for the [native DeepSeek recipe](../lossslice/ds41/README.md).

Set `LOSSLICE_ROOT` to a working directory for model weights, data and results. Each invocation below uses a new output directory. The training jobs write their metrics on rank zero.

## Gemma-4-E4B-it

Use the checkpoint at `GEMMA`, a training file `TRAIN` in gzipped JSON Lines format and a disjoint JSON array `HELDOUT`. Each record contains equal-length `input_ids` and `labels` arrays. At each supervised token, the label is the token ID. Mask all other labels with `-100`, including the first token. The runtime shifts labels once. Use at least eight held-out examples, a multiple of eight, with at least 160 tokens in each of the first two.

```bash
work="$LOSSLICE_ROOT/gemma"
mkdir -p "$work"
python -m lossslice.scripts.prepare_gemma_packs --data "$TRAIN" --out "$work/packs"
python -m lossslice.scripts.gemma_cpu_gate --checkpoint "$GEMMA" \
  --panel "$HELDOUT" --out "$work/parity.json"

for mode in full suffix tight_span exact; do
  torchrun --standalone --nproc_per_node=8 -m lossslice.scripts.run_gemma_sft \
    --checkpoint "$GEMMA" --data "$TRAIN" --eval-panel "$HELDOUT" \
    --packs "$work/packs" --gate "$work/parity.json" --mode "$mode" \
    --out "$work/$mode" --final-serving-only
done
```

The native run uses FSDP2, BF16 computation, FP32 master weights and a vocabulary projection restricted to supervised rows. `exact` is LossSlice. `--final-serving-only` exports the final checkpoint without writing intermediate optimizer states. Omit that flag for resumable training.

The pack builder uses deterministic best-fit packing with whole examples. It creates a new schedule for the supplied examples. For an existing experiment, reuse the original `steps.jsonl` and `packing_stats.json` together. Compare the same schedule, attention backend and loss head. The [short baseline](../lossslice/scripts/gemma_strong_baseline.py) selects 26 steps with eight full 32K packs each, then moves supervision to the end on the first seven batches as a control.

### Controlled writeback and looped depth

Generate the small FP32 comparisons once.

```bash
python -m lossslice.scripts.gemma_writeback_gate --out "$work/writeback.json"
python -m lossslice.scripts.depth_gate --out "$work/depth.json"
```

- [Writeback](../lossslice/scripts/run_writeback.py) uses the same `--checkpoint`, `--data`, `--packs` and `--eval-panel`. Supply `--gate "$work/writeback.json"`, `--alpha 0.5`, a new `--out` and `--phase train --arm B128`. Compare `exact`, `B0`, `B32` and `B128` on the same weights. Use `--phase pilot` for a short check or `--phase bench` for matched timings.
- [Looped depth](../lossslice/scripts/gemma_depth.py) takes the native parity file, `--depth-gate "$work/depth.json"`, `--checkpoint`, `--data`, `--packs` and `--out`. A case such as `p1r2` repeats the Reader block with tied parameters while computing the Producer once.
- Both recipes launch on eight ranks. The matched timing and loop controls require full-length batches. Training accepts variable-length packs.

## Controlled Qwen and GLM backbones

The packaged [YAML examples](../lossslice/configs/) describe the checkpoint, task, input and parallel layout. For gradient comparisons, point `data` to a short tokenized sample and choose a device that fits an unsharded FP32 model. Configure both families for a joint comparison. Use `run_gate --report` to write a combined JSON report for `run_moe`.

```bash
python -m lossslice.scripts.run_gate --config "$GATE_CONFIG" --report "$LOSSLICE_ROOT/gate.json"
torchrun --standalone --nproc_per_node=8 -m lossslice.scripts.run_moe \
  --task sft --model qwen3_moe --checkpoint "$QWEN" --nodes 0 --cp 8 \
  --families hysparse2 deepseek_v41 --cohort-dirs --lengths 32768 \
  --optimizer compact-gpu --repeat 7 \
  --data "$COHORTS" --data-stats "$COHORTS/dataset_stats.json" \
  --gate "$LOSSLICE_ROOT/gate.json" --out "$LOSSLICE_ROOT/scale"
```

For larger layouts use the corresponding multi-node `torchrun` rendezvous arguments and list the node indices in `--nodes`. Use `--model qwen3` for dense Qwen3-32B and `--model glm4_moe` for GLM-4.5-Air. `--optimizer compact-gpu` runs `CompactAdamW` (FP32 master weights and gradients with GPU-resident BF16 moments), and `--repeat 7` runs two warmup updates followed by five measured updates. `--non-expert-world-shard` shards non-expert tensors across the full world while keeping routed experts on their expert groups.

- **SFT.** `prepare_openresearcher_moe select` reads `verified-seed-*.jsonl.gz` with one trajectory per question. Records contain `qid`, `seed`, `messages`, `tools` and `source_tool_calls`. The `tokenize` subcommand uses the chosen checkpoint's template and writes `<length>/records.jsonl.gz`. Use `--family qwen` or `--family glm`.
- **Frozen GRPO.** Use `run_moe --task grpo --epochs 1 2 4` with paired trajectories under the same length directories. Each pair shares a `frozen_prompt_id`. Supply `environment_reward` of 0 and 1 and corresponding `group_advantage` values. [run_prefix](../lossslice/scripts/run_prefix.py) compares prefix sharing, slicing and both together on shared-prefix groups.
- **Local paths.** [qwen_influence](../lossslice/scripts/qwen_influence.py) isolates local gradients. [qwen_drift](../lossslice/scripts/qwen_drift.py) compares replay budgets. They read `openresearcher-qwen-pool.jsonl.gz` and `swe_smith_traces_32.jsonl.gz`, using the same [split](../lossslice/scripts/qwen_drift.py) and depth check. Search uses 33 distinct questions near 32K, with 8 held out. Code uses 486 training trajectories and 8 held-out issues.
- **Depth.** [qwen_paired](../lossslice/scripts/qwen_paired.py) accepts `--kind depth --case ro-p1r2`. Give `--gate "$work/depth.json"` and place tokenized files under `search/<length>/` or `code/<length>/`. The timing panel uses the seven trajectories closest to each requested length.

## Online GRPO

Use veRL 0.10 with its compatible SGLang runtime, the OpenResearcher browser module, a private search service and the official grader. Install the `verl` extra for the trainer and the `retrieval` extra on the retrieval host. Set `QA` to a directory with disjoint `train.jsonl` and `dev.jsonl` files of 1,000 and 128 questions. Each row has `qid`, `question` and `answer`. `TEACHER` supplies the browser tool declarations in a compressed trajectory file.

```bash
python -m lossslice.scripts.prepare_openresearcher_qa --source "$QA" \
  --teacher "$TEACHER" --output "$LOSSLICE_ROOT/prepared"
export LOSSSLICE_SFT_FULL_CHECKPOINT="$work/full/serving"
LOSSSLICE_VERL_ARM=exact bash lossslice/scripts/run_verl_grpo.sh
```

Set `OPENRESEARCHER_SEARCH`, `OPENRESEARCHER_JUDGE` and `OPENRESEARCHER_GRADER` for your deployment. The three arms are `full`, `suffix` and `exact`. Compare learner time separately from the iteration that includes rollout waits and validation. The [CPU search patches](../lossslice/configs/) are optional alternatives for an existing OpenResearcher search service.

## Task evaluation

**BrowseComp-Plus.** Prepare the official decoded questions (`query_id`, `query`, `answer`), training questions (`qid`, `question`) and Parquet document shards. The [preparation command](../lossslice/scripts/prepare_browsecomp_plus.py) accepts both question files as JSONL.gz and writes an SQLite document store. Configure `BCP_PANEL`, `BCP_GRADER`, `BCP_ACTOR`, `BCP_JUDGE` and `BCP_DENSE`. The actor and judge use chat completions URLs. The retrieval service exposes `/search`.

```bash
bash lossslice/scripts/run_browsecomp_plus.sh --actor-model "$ACTOR_NAME" --judge-model "$JUDGE_NAME"
```

For a controlled Gemma export, use `python -m lossslice.integrations.writeback_serving "$EXPORT" "$VIEW"`. Launch the SGLang actor on `$VIEW` with `SGLANG_EXTERNAL_MODEL_PACKAGE=lossslice.integrations.sglang_controlled` and `LOSSSLICE_WRITER="$EXPORT"`. The serving adapter uses one tensor-parallel rank, Triton attention and eager execution.

**SWE-bench Verified.** Supply the agent-only instance list in `SWE_INSTANCES`, an installed SWE-agent CLI and a model and sandbox configuration in `SWE_AGENT_CONFIG`. Start one endpoint per replica. The launcher partitions the input, runs the 75-call policy and merges predictions in the original order. The official SWE-bench evaluator scores the resulting `preds.json`.

```bash
bash lossslice/scripts/run_swebench_replicas.sh "$ENDPOINT_A" "$ENDPOINT_B"
python -m lossslice.eval.paired_outcomes swe "$OFFICIAL_REPORT"
```

Use `paired_outcomes bcp` on graded question files. Save each method's summary, then use `paired_outcomes compare Full=full.json LossSlice=sliced.json` for a question- or issue-matched comparison.

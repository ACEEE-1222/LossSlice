# LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers

An agent can read a long tool result and learn from a short reply. In a shared-KV Transformer, the lower **Producer** layers encode the entire conversation. The upper **Reader** layers can use that memory while updating only the positions that contribute to the loss.

```text
Sequence       prompt    action    tool output    action
Supervision       ·        ●            ·           ●
                  │        │            │           │
Producers         ■        ■            ■           ■
                  └────────┴── shared KV ┴───────────┘
Readers                    ●                        ●
```

The diagram shows the read-only case. Each query retains its original causal mask.

- **Class I · Read-only.** Trace the supervised positions through the Readers. With zero writeback the same positions suffice at every layer, including during backpropagation.
- **Class II · Local writeback.** Include the earlier positions whose updated states feed a supervised prediction. Exact slicing follows these dependencies layer by layer.
- **Bounded replay.** Cap the local history rebuilt before each supervised span. This approximates Class II while preserving access to the Producer memory.
- **Context parallelism.** Redistribute active rows by all-to-all so long gaps on one GPU do not leave the remaining work concentrated on another.

## Try the planner

Run from the repository root with Python 3.10 or newer. No packages, checkpoints or GPU required.

```bash
python - <<'PY'
from lossslice import reader_plan
for radii in [(0, 0), (1, 1)]:
    print(reader_plan((2, 7), (0, 8), radii).rows)
PY
```

Two supervised positions in eight tokens need **2 → 2 → 2** rows with read-only Readers. Two Readers that each use one predecessor need **6 → 4 → 2** rows. Both cases use the same eight Producer positions.

## Run the CPU tests

```bash
python -m pip install -e '.[test]'
pytest -q
ruff check .
```

The suite includes tiny models, multi-process gradient comparisons and the native DeepSeek layout and timing tests. [Integration tests](integration_tests/) cover optional CUDA and veRL dependencies.

## Reproduce the experiments

Use the [experiment guide](docs/REPRODUCE.md) for input formats, launch commands and how to compare runs. Model weights and datasets are supplied separately.

| Experiment | Entry points |
| --- | --- |
| Gemma-4-E4B-it SFT and matched baselines | [SFT](lossslice/scripts/run_gemma_sft.py) · [Full, Suffix, Tight Span and LossSlice](lossslice/scripts/gemma_strong_baseline.py) |
| Online GRPO with veRL and SGLang | [Training](lossslice/scripts/run_verl_grpo.sh) · [Response alignment](lossslice/integrations/rollout.py) |
| Controlled 30B–106B scaling and frozen GRPO | [Sharded training](lossslice/scripts/run_moe.py) · [Replay](lossslice/scripts/run_replay.py) · [Prefix sharing](lossslice/scripts/run_prefix.py) |
| Native DeepSeek-V4.1-Flash | [64-GPU LoRA recipe](lossslice/ds41/README.md) · [Paired timings](lossslice/ds41/metrics.py) |
| Local writeback and gradient decay | [Gemma](lossslice/scripts/run_writeback.py) · [Path sensitivity](lossslice/scripts/qwen_influence.py) · [Replay divergence](lossslice/scripts/qwen_drift.py) |
| Looped depth | [Gemma](lossslice/scripts/gemma_depth.py) · [Qwen](lossslice/scripts/qwen_paired.py) |

## Code map

Start with [the design](docs/DESIGN.md) or follow a batch through the code.

| Directory | Responsibility |
| --- | --- |
| [planner](lossslice/planner/) | Trace dependencies and assign active positions to ranks |
| [ops](lossslice/ops/) | Move rows, build attention masks and route experts |
| [models](lossslice/models/) | Connect plans to native and controlled model implementations |
| [trainers](lossslice/trainers/) | Pack examples, compute losses and update parameters |
| [ds41](lossslice/ds41/) | Run native DeepSeek attention and expert-parallel LoRA |
| [integrations](lossslice/integrations/) | Connect rollouts, retrieval and model serving |
| [eval](lossslice/eval/) | Compare gradients, prediction distributions and task outcomes |

## Citation and license

Citation details will follow the paper release. This repository is private. See [LICENSE](LICENSE) for the current terms.

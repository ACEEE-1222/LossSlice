<div align="center">

<img src="assets/banner.jpg" alt="LossSlice — Read All. Update Only What Matters." width="100%" />

<h1>LossSlice</h1>

<p><strong>Decoupling Context Access from Token Updates in Shared-KV Transformers</strong></p>

<!-- Uncomment when arXiv and Project Page go live:
[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square)](https://arxiv.org/abs/XXXX.XXXXX)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb?style=flat-square)](https://aceee-1222.github.io/LossSlice/)
-->

[![Design](https://img.shields.io/badge/Docs-Design%20%26%20Reproduce-4E82B4?style=flat-square)](docs/DESIGN.md)
[![Models](https://img.shields.io/badge/Models-DeepSeek--V4.1%20%7C%20Gemma--4-52946F?style=flat-square)](#reproducing-experiments)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](pyproject.toml)
[![Status](https://img.shields.io/badge/Repository-Private-223044?style=flat-square)](LICENSE)

<p>
  <a href="#overview">Overview</a> &bull;
  <a href="#headline-results">Results</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#reproducing-experiments">Reproduce</a> &bull;
  <a href="#code-map">Code Map</a> &bull;
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

In multi-turn agent post-training, short assistant actions alternate with lengthy tool observations: only **9–15%** of tokens contribute directly to the training loss, yet later predictions still depend on the entire preceding context. **LossSlice** exploits cross-layer KV sharing to separate *how much context upper layers read* from *which positions they update*. Lower **Producer** layers encode the full sequence once into shared KV memory; upper **Reader** layers attend to that full memory while executing only the positions required by the loss.

- **Exact Slicing for Read-Only Readers (Class I · Gemma-4):** Traces dependencies backward from supervised positions and skips all unsupervised reader updates while preserving every parameter gradient.
- **Exact & Bounded Replay for Local Writeback (Class II · DeepSeek-V4.1-Flash):** Tracks sliding-window cones layer by layer, or caps reconstructed local history to one window per span (`B128`), cutting reader rows from `79.3%` to `26.2%` while removing `94.3%` of post-tool KL divergence.
- **Context-Parallel Load Balancing:** A differentiable boundary All-to-All redistributes active rows evenly across GPUs so skewed tool gaps do not stall straggler ranks.
- **Looped-Depth Efficiency:** Repeating read-only layers under sparse supervision adds just **15%** of full-training marginal step cost per extra pass on Gemma-4.

## Headline Results

| Model | Task & Context | Method | Active Reader Rows | Speedup vs. Full | Quality & Memory |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **DeepSeek-V4.1-Flash** (748B LoRA, 64 GPUs) | Search SFT · 32K | Bounded Replay (`B128`) | `26.2%` | **1.54×** (`1.21×–1.72×` on 8K–96K) | Held-out NLL `0.6380` (= Full), `-5.4 GiB/GPU` |
| **Gemma-4-E4B-it** (Native Class I, 8 GPUs) | Search / Code SFT · 32K | Exact (`LossSlice`) | `8.9%` / `14.7%` | **1.47× / 1.37×** (`1.44× / 1.34×` vs. Tight Span) | Matches BrowseComp-Plus (`19.28%`) & SWE-bench (`9.60%`) |
| **Gemma-4-E4B-it** (`veRL` + SGLang, 8 GPUs) | Online GRPO (64 steps) | Exact (`LossSlice`) | `14.8%–32.0%` | **1.20×** policy update (`1.19×` learner) | BrowseComp-Plus `18.67%` (within 1.5 pts) |
| **GLM-4.5-Air** (106B MoE, 24 GPUs) | Search SFT · 128K | Class I / Class II `B128` | `8.9%` / `22.8%` | **1.56× / 1.45×** | Exact FP32 gradient parity (`≤ 3.15e-5`) |
| **Qwen3-30B-A3B / 32B** (8–16 GPUs) | Search & Code · 32K–128K | Class I / Class II `B128` | — | **1.28×–1.53× / 1.25×–1.56×** | `1.1%–7.6%` faster with All-to-All rebalancing |

## Quickstart

### 1. Try the dependency planner (pure Python, no GPU required)

```bash
python - <<'PY'
from lossslice import reader_plan

targets, offsets = (2, 7), (0, 8)
print("Class I  (w=0, exact):", reader_plan(targets, offsets, (0, 0)).rows)
print("Class II (w=1, exact):", reader_plan(targets, offsets, (1, 1)).rows)
print("Class II (w=1, B=1):  ", reader_plan(targets, offsets, (1, 1), mode="replay", replay_radius=1).rows)
PY
```

With two supervised positions in an 8-token sequence, read-only readers execute **2 → 2 → 2** rows; two local-writeback readers with radius 1 execute **6 → 4 → 2** rows under exact slicing and **4 → 4 → 2** rows under `B=1` replay, while every mode reads the same full 8-token Producer KV.

### 2. Install and run the CPU test suite

```bash
python -m pip install -e '.[test]'
pytest -q
ruff check .
```

The CPU suite covers dependency planning, exact FP32 gradient checks on tiny native and controlled models, multi-process parallel parity, and native DeepSeek layout and timing verification. Optional CUDA and `veRL` tests live in [integration_tests/](integration_tests/).

## Reproducing Experiments

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for data formats, environment setup, and evaluation protocols, and [lossslice/ds41/README.md](lossslice/ds41/README.md) for the 64-GPU native DeepSeek-V4.1-Flash LoRA setup.

| Experiment | Entry Points |
| :--- | :--- |
| **Native DeepSeek-V4.1-Flash (64 GPUs)** | [64-GPU LoRA guide](lossslice/ds41/README.md) · [Trainer](lossslice/ds41/train.py) · [Paired metrics](lossslice/ds41/metrics.py) |
| **Gemma-4-E4B-it SFT & matched baselines** | [SFT](lossslice/scripts/run_gemma_sft.py) · [Full / Suffix / Tight Span / LossSlice](lossslice/scripts/gemma_strong_baseline.py) |
| **Online GRPO (`veRL` + SGLang)** | [Launcher](lossslice/scripts/run_verl_grpo.sh) · [Rollout alignment](lossslice/integrations/rollout.py) |
| **Controlled 30B–106B scaling & frozen GRPO** | [Sharded SFT / GRPO](lossslice/scripts/run_moe.py) · [Bounded replay](lossslice/scripts/run_replay.py) · [2D prefix](lossslice/scripts/run_prefix.py) |
| **Local writeback & gradient decay** | [Controlled Gemma](lossslice/scripts/run_writeback.py) · [Path sensitivity](lossslice/scripts/qwen_influence.py) · [Replay KL](lossslice/scripts/qwen_drift.py) |
| **Looped depth** | [Gemma loops](lossslice/scripts/gemma_depth.py) · [Qwen loops](lossslice/scripts/qwen_paired.py) |

<details>
<summary><strong>Quick launch examples (Gemma-4 SFT &amp; DeepSeek-V4.1-Flash)</strong></summary>

```bash
# Gemma-4-E4B-it exact slicing (8 GPUs, FSDP2)
torchrun --standalone --nproc_per_node=8 -m lossslice.scripts.run_gemma_sft \
  --checkpoint "$GEMMA" --data "$TRAIN" --eval-panel "$HELDOUT" \
  --packs "$LOSSLICE_ROOT/gemma/packs" --gate "$LOSSLICE_ROOT/gemma/parity.json" \
  --mode exact --out "$LOSSLICE_ROOT/gemma/exact" --final-serving-only

# Native DeepSeek-V4.1-Flash paired 32K LoRA comparison (8 nodes x 8 GPUs)
torchrun --nnodes=8 --node_rank="$NODE_RANK" --nproc_per_node=8 \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  -m lossslice.ds41.train --paired --cp 16 --ep 32 --tag native50 \
  --lengths 32768 --modes full tight exact b128 b0 b256 \
  --warmup 2 --steps 48 --cycle 25 --validate 4 --save
```

</details>

## Code Map

Read [docs/DESIGN.md](docs/DESIGN.md) for the end-to-end data flow from a loss mask to a distributed training step.

| Directory | Responsibility |
| :--- | :--- |
| [lossslice/planner/](lossslice/planner/) | Backward dependency tracing, CP rank layouts, and 2D prefix scheduling |
| [lossslice/ops/](lossslice/ops/) | Differentiable All-to-All relocation, packed sparse attention masks, and expert hooks |
| [lossslice/models/](lossslice/models/) | Native Gemma-4, controlled Class I/II Gemma / Qwen3 / GLM-4.5-Air, and looped depth |
| [lossslice/trainers/](lossslice/trainers/) | Packed SFT, fixed-rollout GRPO/PPO, sharded AdamW, and replay drift evaluation |
| [lossslice/ds41/](lossslice/ds41/) | Native DeepSeek-V4.1-Flash compact readers, variable-size EP LoRA, and SM120 kernels |
| [lossslice/integrations/](lossslice/integrations/) | `veRL` online GRPO engine, SGLang rollout sync, and OpenResearcher retrieval |
| [lossslice/eval/](lossslice/eval/) | FP32 gradient parity gates, path influence probes, BrowseComp-Plus, and SWE-bench |

## Citation

```bibtex
@misc{lossslice2026,
  title={LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers},
  year={2026}
}
```

## License & Acknowledgements

This repository is currently private; see [LICENSE](LICENSE) for terms. Built on top of PyTorch, Hugging Face Transformers, NVIDIA NeMo Automodel, veRL, and SGLang.

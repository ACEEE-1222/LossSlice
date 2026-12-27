# DeepSeek-V4.1-Flash on 64 GPUs

This is the native LoRA path. The [controlled model](../models/deepseek_v41.py) uses a different backbone. Both implement local writeback.

## What runs

- [loader.py](loader.py) reads the released checkpoint, converts packed FP4 and FP8 weights to frozen BF16 where required and shards Engram tables across the world. Expert parallelism partitions 384 routed experts.
- [forward.py](forward.py) runs all 20 Producers. [reader.py](reader.py) constructs the shared memory at the boundary, then executes the planned rows across 20 Readers. Local attention uses the original positions and up to 127 predecessors. Gradients flow through the shared memory.
- [experts.py](experts.py) applies rank-8 LoRA with alpha 32 to attention projections and routed experts. Adapter parameters use FP32 masters and BF16 matmuls. The optimizer is AdamW with no weight decay, gradient clipping at 1 and a default learning rate of `1e-5`.
- [plan.py](plan.py) maps the active positions onto context-parallel ranks. All arms restrict the vocabulary projection to supervised rows.

| Arm | Reader computation |
| --- | --- |
| `full` | Native dense-row execution |
| `dense` | Compact kernels with all rows, for a runtime control |
| `tight` | Exact dependencies of the interval spanning supervised positions |
| `exact` | Exact dependencies of the supervised positions |
| `b0`, `b128`, `b256` | Bound the additional local history per supervised span |

## Environment

The reference run used Python 3.12, PyTorch 2.13.0 with CUDA 13.0, Transformers 5.22.2, TileLang 0.1.12 and tile-kernels 1.0.0. Install [NeMo Automodel at the tested revision](https://github.com/NVIDIA-NeMo/Automodel/tree/32e70a663e8c646c87f1b805fdb5a194f22cbbf1) and its model dependencies. [sm120.py](sm120.py) and [mhc120.py](mhc120.py) contain the SM120 kernel adaptations.

Install LossSlice in editable mode on each node. Set `DEEPSEEK_MODEL` to the checkpoint directory with the native tokenizer and `encoding/` module. Work from a dedicated run directory with the same relative paths on all nodes.

## Prepare the input

`CANDIDATES` is a gzipped JSON Lines file of OpenResearcher trajectories. Each record has `qid`, `seed`, `tools` and `messages` starting with a system turn. Use the model's own encoding, including thinking tokens.

```bash
python -m lossslice.ds41.data "$DEEPSEEK_MODEL" "$CANDIDATES" data --limit 144
```

Copy the resulting `data/` directory to each node or mount it read-only. A prefix of length L needs L+1 tokens and at least one supervised prediction before L. Each context-parallel group owns one prefix. For 64 ranks and CP16, a step processes four trajectories. The main run needs at least 116 eligible trajectories at 32K, including 16 held out. Increase the candidate pool if necessary.

## Launch

Set `NODE_RANK` to 0–7, and set the same `MASTER_ADDR` and `MASTER_PORT` on all nodes. Run the following function and launches on each host.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
export LS_MHC=1 LS_EXPERT_CHUNK=98304
run_ds41() {
  local entry="$1"
  shift
  torchrun --nnodes=8 --node_rank="$NODE_RANK" --nproc_per_node=8 \
    --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
    -m "lossslice.ds41.$entry" "$@"
}
run_ds41 parity --cp 8 --ep 32 --length 8192 --modes full full exact b128
run_ds41 train --paired --cp 16 --ep 32 --tag native50 --lengths 32768 \
    --modes full tight exact b128 b0 b256 --warmup 2 --steps 48 \
    --cycle 25 --validate 4 --save
```

Each arm starts from the same adapter weights. [Paired training](paired.py) rotates execution order on each matched batch and restores each arm's independent weights and optimizer state. All 50 steps update parameters. The two warmup steps are excluded from timing. A 25-step cycle visits 100 examples twice. Validation uses the final four complete batches.

The first 32 ranks own expert adapter shards. Rank zero also saves the shared parameters. Keep the same rank-to-node mapping when restoring from local disks.

## Read the results

On the rank-zero host, run

```bash
python -m lossslice.ds41.metrics runs/native50/timing.jsonl
```

For each length and mode, `xfull` and `xtight` are ratios of summed wall times. `min_ratio`, `median_ratio` and `max_ratio` describe individual matched steps against Full. `hbm` is peak allocated GiB across ranks and measured steps. The step includes batch construction, forward, recomputation, backward, communication, gradient synchronization and AdamW. Switching arms, exporting checkpoints and validation are timed separately from updates.

To compare independently trained checkpoints with full history, run on all nodes

```bash
run_ds41 cross --tag native50 --cp 16 --ep 32 --length 32768 --batches 4
```

For a fixed-checkpoint replay sweep use `run_ds41 sweep --load runs/native50/32768-exact --cp 16 --ep 32 --length 32768 --offset "$FIRST_HELDOUT" --batches 4`. Set `FIRST_HELDOUT` to the number of complete eligible batches minus four. Add `--gradient-batches 4` for path sensitivity. The first four predictions after a turn boundary are scored separately. [crossover.py](crossover.py) varies checkpoint and replay budget together.

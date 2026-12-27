# From a loss mask to a training step

The key invariant is that a Reader row can disappear while its original token remains available in the Producer memory. The planner decides which rows survive. The runtime decides where to execute them.

## 1. Find the prediction rows

[Packed.build](../lossslice/trainers/runtime.py) joins examples and records their boundaries. A label at index `j` supervises the query at `j - 1`. The first label of each sample is masked with `-100`. Positions in the plan refer to the original packed sequence, even after compaction.

For a sample of length eight with non-masked labels at indices 3 and 7, the requested query rows are 2 and 6. The two labels, their logits and all later reductions use this order. The [veRL adapter](../lossslice/integrations/rollout.py) derives the same indices from unpadded prompts and response masks.

## 2. Trace dependencies backward

[reader_plan](../lossslice/planner/dependency.py) returns one sorted row set per Reader input and a final set of output rows. Start at the loss and work toward the Producer boundary. For every requested position, add its local predecessors within the same packed sample. Merge overlaps before continuing to the previous layer.

With query rows 2 and 6 and two Readers of radius one, the exact plan is

```text
Reader 1 input     0  1  2  ·  4  5  6  ·
Reader 2 input     ·  1  2  ·  ·  5  6  ·
Output             ·  ·  2  ·  ·  ·  6  ·
```

Every edge needed for either prediction is present. Producer KV stays differentiable, so an observation can still receive a gradient through the memory even if the Readers skip its row. With radius zero, the two output rows alone suffice throughout the Reader stack.

| Mode | Requested rows and history |
| --- | --- |
| `full` | Every position |
| `suffix` | First supervised position through the sample end, with exact dependencies |
| `tight_span` | First through last supervised position, with exact dependencies |
| `exact` | Supervised positions and their exact dependencies |
| `replay` | Supervised positions with a cap on reconstructed local history |

Replay bounds the total reach across layers. A window of 128 has 127 predecessors and the query itself. A budget of 128 admits up to 128 earlier positions per supervised span. It restores all direct neighbors at the first prediction, but their own histories can still be incomplete.

## 3. Execute a plan

1. The [model adapter](../lossslice/models/) runs Producers on the complete input and builds shared memory. An attention mask can still restrict visibility by position, sample, head or window.
2. [Layouts](../lossslice/planner/layout.py) partition sorted row IDs. Owner placement keeps each row on its original context rank. Balanced placement spreads the active rows across ranks.
3. [Relocation](../lossslice/ops/relocate.py) sends activations to their assigned rank. Autograd reverses the all-to-all exchange using the transposed split counts.
4. [Attention](../lossslice/ops/context.py) uses original positions for causality, position encoding and window distance. Compact neighbors can be thousands of tokens apart in the source. Padding does not create new keys.
5. The [learner](../lossslice/trainers/moe_learner.py) evaluates the supervised rows, computes the objective and updates trainable weights. A valid timing comparison uses the same loss projection in every arm.

## 4. Match the model to the experiment

- **Gemma.** [Gemma4Adapter](../lossslice/models/gemma4.py) uses native shared-KV layers. [The writeback variant](../lossslice/models/gemma_writeback.py) adds local dependencies for a controlled comparison.
- **Qwen and GLM.** [The loader](../lossslice/models/loader.py) adapts checkpoint backbones to controlled Reader topologies. The configuration names `hysparse2` and `deepseek_v41` select those topologies.
- **DeepSeek-V4.1-Flash.** [The native implementation](../lossslice/ds41/README.md) builds the model from its released weights. Its NumPy plan is checked against the reference planner. The native runs train LoRA parameters.

## 5. Interpret a comparison

[Gradient checks](../lossslice/eval/parity_gate.py) use the same weights, inputs and prediction rows to compare Full with exact execution. [Influence probes](../lossslice/eval/influence.py) isolate the gradient through local writeback while retaining the shared-memory read in the forward pass.

To measure truncation, compare two executions at fixed weights. To compare learned checkpoints, restore the same full history for both. [Paired task outcomes](../lossslice/eval/paired_outcomes.py) use matched questions or issues. These measurements answer different questions.

For distributed timing, report the ratio of total baseline time to total method time on matched updates. Pair individual steps to expose the range. In online RL, policy update, learner, rollout wait and validation have different timing boundaries.

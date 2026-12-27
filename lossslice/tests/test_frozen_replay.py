"""Compare the frozen learner against a dense computation with the same history."""

import torch

from ..models.loader import ShardedPolicy
from ..scripts.depth_gate import compare, tiny
from ..trainers.benchmark_data import token_advantage
from ..trainers.moe_learner import Strategy, score_frozen
from ..trainers.paired_replay import REPLAY
from ..trainers.replay_drift import _differentiate
from ..trainers.runtime import Packed, Parallel


def test_frozen_replay_gradients():
    torch.manual_seed(6148)
    torch.set_num_threads(2)
    model = ShardedPolicy(tiny("deepseek_v41").train().float())
    rows = []
    for j, n in enumerate((231, 196)):
        ids = torch.randint(0, 71, (n,)).tolist()
        labels = [v if (i in (6, 7, 15, 64, 65) or i >= n - 4) else -100 for i, v in enumerate(ids)]
        rows.append(dict(input_ids=ids, labels=labels, group_advantage=float(2 * j - 1)))
    mesh = Parallel()
    batch = Packed.build(rows, "cpu")
    baseline = score_frozen(
        model, batch, mesh, REPLAY["Exact"], token_advantage(batch), exact_reference=True
    )

    def gradients(method, ckpt):
        model.adapter.activation_checkpointing = ckpt
        _, r = _differentiate(model, batch, mesh, method, baseline)
        gradients = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }
        if len(gradients) != len(list(model.parameters())):
            raise ValueError("incomplete frozen learner gradient")
        return r["loss"], gradients, []

    for arm in REPLAY.values():
        source = (
            Strategy("full", True) if arm.radius is None else Strategy("flat", True, arm.radius)
        )
        result = compare(gradients(source, False), gradients(arm, True))
        assert result["missing_gradients"] == 0
        assert not result["structural_bypass"]

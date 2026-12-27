"""One-based post-observation diagnostics at supervised actions only."""

import torch
import torch.distributed as dist

from ..trainers.moe_learner import Strategy

LABELS = ("1", "2", "3", "4", "5-8", "9-16", "17-32", "33-64", ">64")
LIMITS = (1, 2, 3, 4, 8, 16, 32, 64)
COLS = ("count", "kl", "nll_ref", "nll", "flip", "gold_logprob_abs_diff")


def observation(gap, family):
    """Require a real tool handoff. Exclude XML parser feedback and initial prompts."""
    if family == "gemma":
        return 50 in gap and 51 in gap and gap.index(50) < gap.index(51)
    if 151665 in gap and 151666 in gap and gap.index(151665) < gap.index(151666):
        return True
    # SWE-smith XML trajectories encode the environment as a user turn.
    return gap[:4] == [198, 151644, 872, 198] and (
        gap[4:9] in ([46, 7347, 59329, 3495, 510], [7771, 3210, 10_613, 7790, 323])
        or gap[4:7] == [37763, 367, 25]
    )


def offsets(sample, family="qwen"):
    """Map supervised label indices, before applying the causal shift, to offsets."""
    ids, labels = sample["input_ids"], sample["labels"]
    output = {}
    i, last = 1, None
    while i < len(ids):
        if labels[i] == -100:
            i += 1
            continue
        start = i
        while i < len(ids) and labels[i] != -100:
            i += 1
        # Nebius supervises the opening <|tool_response> immediately after
        # <tool_call|>. OpenResearcher masks the opener with the tool result.
        # Match the template while preserving the original response boundary.
        left = last
        if family == "gemma" and last is not None and ids[last - 2 : last] == [49, 50]:
            left -= 1
        if last is not None and observation(ids[left:start], family):
            output.update((j, j - start + 1) for j in range(start, i))
        last = i
    return output


def take(batch, mesh, family="qwen", limit=None):
    labels = {}
    for base, sample in zip(batch.offsets[:-1], batch.samples, strict=True):
        labels.update(
            (base + i - 1, k)
            for i, k in offsets(sample, family).items()
            if limit is None or k <= limit
        )
    use = batch.indices(mesh, True)
    ordinal = [labels.get(batch.targets[i], 0) for i in use.tolist()]
    d = use.new_tensor(ordinal)
    index = torch.nonzero(d > 0, as_tuple=True)[0]
    return index, batch.gold[use[index]], d[index]


def reduce_logits(ref, logits, gold, delta, size=128):
    """KL(P_exact || P_candidate) at full vocabulary, with FP64 normalization."""
    if ref.shape != logits.shape or len(gold) != len(ref) or len(delta) != len(gold):
        raise ValueError("unaligned probe rows")
    total = torch.zeros(len(LABELS), len(COLS), device=ref.device, dtype=torch.float64)
    bins = torch.bucketize(delta, delta.new_tensor(LIMITS))
    for a in range(0, len(gold), size):
        b = a + size
        p, q = ref[a:b].double().log_softmax(-1), logits[a:b].double().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        token = gold[a:b, None]
        lp, lq = p.gather(1, token).flatten(), q.gather(1, token).flatten()
        values = torch.stack(
            (torch.ones_like(lp), kl, -lp, -lq, p.argmax(1) != q.argmax(1), (lp - lq).abs()), dim=1
        )
        total.index_add_(0, bins[a:b], values)
    return total


def summary(total):
    def metrics(row):
        n, kl, ref, nll, flips, absolute = row
        if not n:
            return {"count": 0}
        return dict(
            count=int(n),
            kl_vs_exact=kl / n,
            nll_reference=ref / n,
            nll=nll / n,
            nll_diff=(nll - ref) / n,
            flips=int(flips),
            top1_flip_rate=flips / n,
            mean_abs_logprob_error=absolute / n,
        )

    return {
        "offsets": dict(zip(LABELS, map(metrics, total.tolist()), strict=True)),
        "first_four": metrics(total[:4].sum(0).tolist()),
        "all": metrics(total.sum(0).tolist()),
    }


@torch.no_grad()
def measure(model, mesh, batches, strategies, family="qwen", limit=None):
    model.eval()
    totals = {}
    for batch in batches:
        index, gold, delta = take(batch, mesh, family, limit)

        def predict(strategy, batch=batch, index=index):
            return model(
                batch,
                mesh,
                mode=strategy.mode,
                balance=True,
                replay_radius=strategy.radius,
                logits=True,
                logit_indices=index,
            )

        reference = predict(Strategy("exact", True))
        for name, strategy in strategies.items():
            test = reference if name == "Exact" else predict(strategy)
            record = reduce_logits(reference, test, gold, delta)
            if name not in totals:
                totals[name] = record
            else:
                totals[name] += record
            del test
        del reference
    results = {}
    for name, record in totals.items():
        if dist.is_initialized():
            dist.all_reduce(record)
        results[name] = summary(record)
        if not results[name]["first_four"]["count"]:
            raise RuntimeError("panel has no verified post-tool actions")
    return results

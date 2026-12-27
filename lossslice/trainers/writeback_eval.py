"""Audit the local-writeback intervention separately from approximation errors."""

import json
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from ..eval.offsets import reduce_logits, summary, take
from ..ops.gradient_reduce import local_tensor
from ..scripts.export_gemma import export_weights
from ..scripts.gemma_strong_baseline import SEED, compare, emit
from ..trainers.moe_learner import Strategy
from ..trainers.pack_plan import file_sha
from ..trainers.runtime import Packed
from ..trainers.telemetry import write_json

ARMS = {
    "full": Strategy("full"),
    "tight_span": Strategy("tight_span"),
    "exact": Strategy("exact"),
    **{f"B{b}": Strategy("replay", False, b) for b in (128, 32, 0)},
}


def check_gate(path, alpha):
    matches = [
        r for r in json.loads(path.read_text()) if r["alpha"] == alpha and r["radius"] == 127
    ]
    if len(matches) != 1 or matches[0]["radii"] != ([127] * 5 + [0]) * 3:
        raise ValueError("wrong local-writeback model")
    proof = matches[0]
    if set(proof["gradient_comparisons"]) != set(ARMS):
        raise ValueError("missing modes")
    for row in proof["gradient_comparisons"].values():
        if (
            row["missing_gradients"]
            or row["structural_bypass"]
            or row["tensors_checked"] < 1
            or not 0 <= row["abs_loss_diff"] < 1e-5
            or not 0 <= row["rel_l2_grad_diff"] < 2e-4
        ):
            raise ValueError("invalid gradient proof")
    return proof


def snapshot(policy):
    return {n: local_tensor(p).detach().cpu().clone() for n, p in policy.named_parameters()}


@torch.no_grad()
def reset(policy, initial):
    policy.zero_grad(set_to_none=True)
    for n, p in policy.named_parameters():
        local_tensor(p).copy_(initial[n])
    torch.manual_seed(SEED)


def audit(policy, mesh, batch, out):
    policy.train()
    count = torch.tensor(len(batch.targets), device="cuda")
    dist.all_reduce(count)
    ref = base = None
    for name in ("full", "full_repeat", "tight_span", "exact", "B128", "B32", "B0"):
        torch.manual_seed(SEED)
        policy.zero_grad(set_to_none=True)
        method = ARMS["full" if name == "full_repeat" else name]
        loss = -method.evaluate(policy, batch, mesh).sum() * (mesh.dp_world / count.item())
        loss.backward()
        mesh.reduce_gradients(policy)
        val = mesh.mean_metrics(loss).item()
        diffs = compare(policy, ref)
        if ref is None:
            ref, base = diffs, val
            if len(ref) != 668:
                raise RuntimeError(f"expected 623 native and 45 copied tensors, got {len(ref)}")
            emit(out, phase="reference", loss=val, tensors_checked=len(ref), missing_gradients=0)
        else:
            emit(
                out,
                phase="parity",
                arm=name,
                loss=val,
                abs_loss_diff=abs(val - base),
                missing_gradients=0,
                **diffs,
            )
        del loss
    policy.zero_grad(set_to_none=True)
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()


@torch.no_grad()
def post_tool(policy, mesh, samples, names, path=None):
    """Measure within-weight KL. Save matched probe rows for cross-weight KL."""
    policy.eval()
    totals = {}
    rank = dist.get_rank()
    for j, sample in enumerate(samples):
        batch = Packed.build([sample], "cuda")
        index, gold, delta = take(batch, mesh, "gemma", 4)

        def logits(strategy, batch=batch, index=index):
            return policy(
                batch,
                mesh,
                mode=strategy.mode,
                balance=False,
                replay_radius=strategy.radius,
                logits=True,
                logit_indices=index,
            )

        ref = logits(ARMS["exact"])
        payload = dict(delta=delta, gold=gold, index=index)
        for name in names:
            other = ref if name == "exact" else logits(ARMS[name])
            value = reduce_logits(ref, other, gold, delta)
            totals[name] = totals.get(name, 0) + value
            if path is not None:
                payload[name] = other.cpu().contiguous()
            del other
        if path is not None:
            path.mkdir(exist_ok=True, parents=True)
            save_file(
                {k: v.cpu().contiguous() for k, v in payload.items()},
                path / f"panel-{rank + j * mesh.dp_world:02}.safetensors",
            )
        del ref
    for row in totals.values():
        dist.all_reduce(row)
    result = {k: summary(v) for k, v in totals.items()}
    if not result["exact"]["first_four"]["count"]:
        raise ValueError("no matched post-tool rows")
    return result


def split_weights(state):
    extra, original = {}, {}
    for name, value in state.items():
        key = name.replace(".native.", ".")
        if ".native.self_attn." in name and name.endswith(
            (".k_proj.weight", ".v_proj.weight", ".k_norm.weight")
        ):
            extra[key] = value.to(torch.bfloat16).contiguous()
        else:
            original[key] = value
    if len(extra) != 45 or len(extra) + len(original) != len(state):
        raise ValueError("missing or overlapping writeback tensors")
    return original, extra


def export(policy, args):
    state = get_model_state_dict(
        policy, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    if dist.get_rank() == 0:
        base, extra = split_weights(state)
        parent = args.out / "serving"
        draft = parent.with_name("staging-serving")
        source = dict(
            source_epoch=3,
            source_run_manifest_sha256=file_sha(args.out / "run_manifest.json"),
            architecture="controlled local-writeback adaptation of Gemma-4-E4B-it",
            arm=args.arm,
            alpha=args.alpha,
            radii=list(policy.adapter.radii),
            anchor_id=policy.adapter.anchor_id,
        )
        export_weights(Path(args.checkpoint), draft, base, source=source)
        sidecar = draft / "writeback.safetensors"
        save_file(extra, sidecar)
        write_json(
            draft / "local_writeback.json",
            {**source, "sha256": file_sha(sidecar), "count": len(extra)},
        )
        # Make accidental native loading impossible: a controlled loader is required.
        config = draft / "config.json"
        settings = json.loads(config.read_text())
        settings["model_type"] = "lossslice_controlled_gemma4"
        config.rename(draft / "native-config.json")
        write_json(config, settings)
        draft.rename(parent)
    dist.barrier()

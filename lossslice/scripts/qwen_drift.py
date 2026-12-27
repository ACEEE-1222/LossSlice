"""Paired Qwen convergence, exact-policy probes and same-weight frozen learner drift."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from ..eval.offsets import measure
from ..ops.gradient_reduce import local_tensor
from ..trainers.benchmark_data import read_records, token_advantage
from ..trainers.gradients import clip_gradients
from ..trainers.moe_learner import Strategy, score_frozen, train_step
from ..trainers.pack_plan import file_sha
from ..trainers.paired_replay import REPLAY, disjoint_grad, gradient_error, parity, restore
from ..trainers.replay_drift import _differentiate
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import append_jsonl, git_identity, write_json
from .qwen_paired import config, load, verify
from .run_moe import _heldout
from .run_replay import _supervised

PROBES = {**REPLAY, "ExactRepeat": REPLAY["Exact"], "FullBalanced": Strategy("full", True)}


def split(path, name):
    if name == "swe":
        train, hold = _supervised(path)
        if len(train) != 486 or len(hold) != 8:
            raise ValueError("expected 486 training and 8 held-out SWE-smith examples")
        return train[:50], hold
    cohort = sorted(
        [x for x in read_records(path) if 29492 <= len(x["input_ids"]) <= 36044],
        key=lambda x: x["qid"],
    )
    if len(cohort) != 33 or len({x["qid"] for x in cohort}) != 33:
        raise ValueError("expected 33 distinct search examples near 32K tokens")
    test = [i for i in range(1, 33, 4)]
    train = [v for i, v in enumerate(cohort) if i not in test]
    return train * 2, [cohort[i] for i in test]


def emit(path, row):
    if dist.get_rank() == 0:
        append_jsonl(path, row)


def audit(model, initial, mesh, batch, dest, cfg):
    blank = restore(model, initial, cfg.lr)
    del blank
    parity(model, mesh, batch, REPLAY, dest / "zero.jsonl")


def sft(model, initial, mesh, args, cfg, dest, name):
    file = "swe_smith_traces_32.jsonl.gz" if name == "swe" else "openresearcher-qwen-pool.jsonl.gz"
    train, hold = split(args.data / file, name)
    keys = "instance_id" if name == "swe" else "qid"
    if {x[keys] for x in hold} & {x[keys] for x in train}:
        raise ValueError("held-out task leaked")
    if mesh.cp_rank == 0:
        write_json(
            dest / "split.json",
            dict(
                data_sha256=file_sha(args.data / file),
                training=[x[keys] for x in train],
                heldout=[x[keys] for x in hold],
                lengths=[len(x["input_ids"]) for x in train],
            ),
        )
    tests = [Packed.build([row], "cuda") for row in hold]
    count = sum(len(t.targets) for t in tests)
    audit(model, initial, mesh, tests[0], dest, cfg)
    initial_nll = None
    for arm in args.arms:
        optimizer = restore(model, initial, cfg.lr)
        elapsed = 0.0
        start = perf_counter()
        for i in range(51):
            if i % 10 == 0:
                if i or initial_nll is None:
                    nll = sum(_heldout(model, b, mesh) * len(b.targets) for b in tests) / count
                    if not i:
                        initial_nll = nll
                else:
                    nll = initial_nll
                emit(
                    dest / "eval.jsonl",
                    dict(
                        arm=arm,
                        step=i,
                        heldout_full_nll=nll,
                        time_in_updates_s=elapsed,
                        shared_initial_evaluation=(i == 0 and arm != args.arms[0]),
                        total_wall_s=perf_counter() - start,
                    ),
                )
                if mesh.cp_rank == 0:
                    print(name, arm, i, nll, elapsed, flush=True)
                if i in (0, 50) and arm == "Exact":
                    result = measure(model, mesh, tests, PROBES)
                    emit(dest / "fixed_state.jsonl", dict(state=arm, step=i, report=result))
                elif i == 50:
                    result = measure(model, mesh, tests, {arm: REPLAY[arm]})
                    emit(dest / "trained_state.jsonl", dict(state=arm, step=i, report=result))
            if i == 50:
                break
            batch = Packed.build([train[i]], "cuda")
            model.train()
            stats = train_step(model, batch, mesh, optimizer, REPLAY[arm])
            elapsed += stats["t_step_total_s"]
            emit(
                dest / "updates.jsonl",
                dict(
                    arm=arm,
                    step=i + 1,
                    time_in_updates_s=elapsed,
                    total_wall_s=perf_counter() - start,
                    **stats,
                ),
            )
        del optimizer


def matched_batches(data):
    if len(data) < 4 or len(data) % 2:
        raise ValueError("two complete pairs required")
    batches = []
    for x, y in zip(data[::2], data[1::2], strict=True):
        if x["frozen_prompt_id"] != y["frozen_prompt_id"] or (
            x["group_advantage"],
            y["group_advantage"],
        ) != (-1.0, 1.0):
            raise ValueError("unmatched group")
        batches.append(Packed.build([x, y], "cuda"))
    return batches


def frozen(model, initial, mesh, args, cfg, dest, name):
    root = args.data / "replay_panel"
    file = root / (name + ".jsonl.gz")
    manifest = dict(dataset=name, sha256=file_sha(file))
    if mesh.cp_rank == 0:
        write_json(dest / "rollouts.json", manifest)
    # Two observed outcome pairs reused twice in identical order on the Exact path.
    samples = matched_batches(list(read_records(file)))[:2]
    audit(model, initial, mesh, samples[0], dest, cfg)
    optimizer = restore(model, initial, cfg.lr)
    model.eval()
    fixed = [
        score_frozen(model, b, mesh, REPLAY["Exact"], token_advantage(b), exact_reference=True)
        for b in samples
    ]
    for step in range(4):
        j = step % 2
        batch = samples[j]
        report = measure(model, mesh, [batch], PROBES)
        model.train()
        saved = None
        result = {}
        for arm, strategy in PROBES.items():
            scores, stats = _differentiate(model, batch, mesh, strategy, fixed[j])
            here, tensors, unused = disjoint_grad(model, mesh)
            if saved is None:
                saved = {n: p.detach().contiguous().cpu() for n, p in here.items()}
                # Keep the rank-local replicated gradients on host as well for the update.
                restore_grad = {
                    n: local_tensor(p.grad).detach().contiguous().cpu()
                    for n, p in model.named_parameters()
                    if p.grad is not None and n not in saved
                }
                base = scores
                metrics = {"grad_cosine": 1.0, "rel_l2_grad_diff": 0.0}
            else:
                metrics = gradient_error(here, saved)
            err = (scores - base).abs().max()
            dist.all_reduce(err, op=dist.ReduceOp.MAX)
            result[arm] = dict(
                **stats,
                **metrics,
                max_logprob_diff=err.item(),
                tensors_checked=tensors,
                unused=unused,
                policy=report[arm],
            )
            del here
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.grad is not None:
                    local_tensor(p.grad).copy_(saved[n] if n in saved else restore_grad[n])
        norm = clip_gradients(model, mesh, 1.0)
        optimizer.step()
        emit(
            dest / "frozen.jsonl",
            dict(
                step=step + 1,
                pair=j,
                metrics=result,
                norm=norm.item(),
                behavior_s=fixed[j].old_seconds,
                reference_s=fixed[j].ref_seconds,
            ),
        )
        del saved, restore_grad
        if mesh.cp_rank == 0:
            print(name, step, [round(v["grad_cosine"], 6) for v in result.values()], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "gate", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--sft", nargs="*", choices=["swe", "search"], default=[])
    ap.add_argument("--arms", nargs="+", choices=list(REPLAY), default=list(REPLAY))
    ap.add_argument("--frozen", nargs="*", choices=["rebench", "search", "smith"], default=[])
    args = ap.parse_args()
    verify(args.gate, "local-p1r1")
    if not args.sft and not args.frozen:
        ap.error("select at least one --sft or --frozen dataset")
    torch.set_num_threads(3)
    cfg = config(args)
    mesh = Parallel.setup(cfg)
    start = perf_counter()
    try:
        model, initial = load(cfg, "deepseek_v41", mesh)
        for method, courses in [(sft, args.sft), (frozen, args.frozen)]:
            for course in courses:
                dest = args.out / (method.__name__ + "-" + course)
                if mesh.cp_rank == 0:
                    dest.mkdir(parents=True, exist_ok=False)
                    write_json(
                        dest / "source.json",
                        dict(
                            **git_identity(),
                            gate=file_sha(args.gate),
                            cp=8,
                            ep=8,
                            lr=cfg.lr,
                            arms=args.arms,
                            probe_arms=list(PROBES),
                        ),
                    )
                dist.barrier()
                method(model, initial, mesh, args, cfg, dest, course)
                if mesh.cp_rank == 0:
                    write_json(dest / "done.json", dict(total_wall_s=perf_counter() - start))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

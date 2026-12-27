"""Exact local and shared-bank sensitivity at the first action of a real turn."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from ..eval.influence import Influence
from ..eval.offsets import offsets
from ..trainers.pack_plan import file_sha
from ..trainers.paired_replay import REPLAY, parity
from ..trainers.runtime import Packed, Parallel
from ..trainers.telemetry import append_jsonl, git_identity, prepare_output, write_json
from .depth_gate import compare, grad, tiny
from .qwen_drift import split
from .qwen_paired import config, load, verify


def gate():
    torch.manual_seed(61203)
    torch.set_num_threads(2)
    model = tiny("deepseek_v41").train().float()
    model.radii = (3,) * 4
    data = (model, torch.randint(0, 71, (43,)), (0, 43), (34,))
    full = grad(*data, "full", None, False)
    meter = Influence(34, reach=26)
    model.influence_probe = meter
    test = grad(*data, "exact", None, True)
    proof = compare(full, test)
    measured = meter.finish(4)
    if any(measured["reader"][13:]) or not any(measured["total"][13:]):
        raise ValueError("the global bank leaked into the Reader path")
    if not any(measured["reader"][4:13]):
        raise ValueError("the replay path has no multi-hop influence")
    return dict(
        **proof, layer_count=4, local_radius=3, max_reader_outside_cone=max(measured["reader"][13:])
    )


def panel(root, cohort):
    swe = cohort == "swe"
    file = root / ("swe_smith_traces_32.jsonl.gz" if swe else "openresearcher-qwen-pool.jsonl.gz")
    _, test = split(file, cohort)
    examples = []
    for j, row in enumerate(test):
        starts = [i - 1 for i, d in offsets(row).items() if d == 1 and i - 1 >= 1024]
        if starts:
            examples.append((j, row, starts[0]))
    if len(examples) < 4:
        raise ValueError("not enough verified tool handoffs")
    return examples[:4], file_sha(file)


def probe(model, batch, mesh, t):
    model.train()
    model.zero_grad(set_to_none=True)
    meter = Influence(t)
    model.adapter.influence_probe = meter
    try:
        scores = REPLAY["Exact"].evaluate(model, batch, mesh)
        mask = batch.indices(mesh, True) == batch.targets.index(t)
        if scores.shape != mask.shape:
            raise RuntimeError("target alignment")
        loss = -scores[mask].sum()
        loss.backward()
        val = torch.stack((loss.detach().double(), mask.sum().double()))
        dist.all_reduce(val, group=mesh.group)
        if val[1].item() != 1:
            raise ValueError("one prediction row required")
        result = meter.finish(len(model.adapter.radii), mesh.group)
        return dict(loss=val[0].item(), prediction_row=t, **result)
    finally:
        model.adapter.influence_probe = None
        model.zero_grad(set_to_none=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-gate", type=Path, help="Saved CPU check, computed if omitted")
    for name in ("checkpoint", "data", "out", "gate"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    proof = json.loads(args.probe_gate.read_text()) if args.probe_gate else gate()
    if not (
        proof["missing_gradients"] == 0
        and proof["abs_loss_diff"] < 1e-5
        and proof["rel_l2_grad_diff"] < 2e-4
        and proof["max_reader_outside_cone"] == 0
    ):
        raise ValueError("probe gate failed")
    verify(args.gate, "local-p1r1")
    torch.set_num_threads(2)
    cfg = config(args)
    mesh = Parallel.setup(cfg)
    try:
        prepare_output(
            args.out,
            {
                "manifest.json": dict(
                    **git_identity(),
                    proof=proof,
                    cp=8,
                    ep=8,
                    selection="first 4 held-out, first post-tool action after row 1023",
                    derivative="one gold-token NLL at supervised prediction row; BF16 forward",
                    step=0,
                    bank="total includes shared KV; reader holds the shared bank fixed",
                )
            },
        )
        model, initial = load(cfg, "deepseek_v41", mesh)
        del initial
        for name in ("swe", "search"):
            instances, sha = panel(args.data, name)
            for order, (j, row, t) in enumerate(instances):
                batch = Packed.build([row], "cuda")
                if order == 0:
                    parity(model, mesh, batch, ["Exact"], args.out / f"parity-{name}.jsonl")
                record = probe(model, batch, mesh, t)
                if mesh.cp_rank == 0:
                    key = row["instance_id" if name == "swe" else "qid"]
                    append_jsonl(
                        args.out / "profiles.jsonl",
                        dict(
                            heldout_index=j,
                            name=name,
                            task=key,
                            data_sha256=sha,
                            tokens=len(row["input_ids"]),
                            **record,
                        ),
                    )
                    print(name, j, t, record["loss"], max(record["reader"][128:]), flush=True)
        if mesh.cp_rank == 0:
            write_json(args.out / "done.json", dict(tasks=8))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

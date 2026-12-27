"""Freeze natural-length, native-tokenized OpenResearcher cohorts for MoE timing."""

import argparse
import gzip
import json
import os
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory

LENGTHS = (32768, 65536, 131072)
ROLE_SPANS = {
    "qwen": re.compile(r"<\|im_start\|>assistant\n(.*?)(<\|im_end\|>)", re.DOTALL),
    "glm": re.compile(r"<\|assistant\|>(.*?)(<\|observation\|>|<\|endoftext\|>)", re.DOTALL),
}
ROLE_MARKERS = {
    "qwen": ("<|im_start|>", "<|im_end|>"),
    "glm": ("<|assistant|>", "<|observation|>", "<|user|>", "<|system|>", "<|endoftext|>"),
}
_TOKENIZER = None
_FAMILY = ""
_STOPS = set()


def records(paths):
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            yield from map(json.loads, stream)


def select(source: Path, output: Path):
    """Select by source text size with several native tokenizer length estimates."""
    paths = sorted(source.glob("verified-seed-*.jsonl.gz"))
    if not paths:
        raise ValueError("expected verified-seed-*.jsonl.gz with one trajectory per question")
    sizes = {}
    for row in records(paths):
        qid = row["qid"]
        if qid in sizes:
            raise ValueError("expected one trajectory per question ID")
        sizes[qid] = len(json.dumps(row["messages"], ensure_ascii=False, separators=(",", ":")))
    if not sizes:
        raise ValueError("no input trajectories")
    selected = set()
    for length in LENGTHS:
        for chars_per_token in (3.2, 3.9, 4.6, 5.4):
            size = length * chars_per_token
            nearest = sorted(sizes, key=lambda qid: (abs(sizes[qid] - size), qid))[:32]
            selected.update(nearest)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".partial")
    if output.exists() or temp.exists():
        raise FileExistsError(output)
    with gzip.open(temp, "xt", encoding="utf-8", compresslevel=3) as stream:
        for row in records(paths):
            if row["qid"] in selected:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temp.rename(output)
    print(json.dumps({"source_qids": len(sizes), "candidate_qids": len(selected)}), flush=True)


def _setup(checkpoint, family):
    from transformers import AutoTokenizer

    global _TOKENIZER, _FAMILY, _STOPS
    _TOKENIZER = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    _FAMILY = family
    eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
    _STOPS = set(eos if isinstance(eos, list) else [eos])


def _audit(row):
    messages, tools = row["messages"], row["tools"]
    marker = ROLE_MARKERS[_FAMILY]
    raw = json.dumps([messages, tools], ensure_ascii=False)
    if any(tag in raw for tag in marker):
        raise ValueError("literal native role delimiter in source content")
    rendered = _TOKENIZER.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=True
    )
    if _FAMILY == "glm":
        rendered = rendered.rstrip() + "<|endoftext|>"
    spans = list(ROLE_SPANS[_FAMILY].finditer(rendered))
    turns = [message for message in messages if message["role"] == "assistant"]
    if len(spans) != len(turns) or len(turns) != row["source_tool_calls"] + 1:
        raise ValueError("native assistant turns were rewritten")
    encoded = _TOKENIZER(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )
    ids = encoded.input_ids
    starts, ends = zip(*encoded.offset_mapping, strict=True)
    labels = [-100] * len(ids)
    counts = Counter()
    for span, turn in zip(spans, turns, strict=True):
        body = span[1]
        thought = turn.get("reasoning_content", "").strip()
        if thought and thought not in body:
            raise ValueError("assistant reasoning was dropped by the native template")
        calls = turn.get("tool_calls", ())
        if body.count("<tool_call>") != len(calls) or body.count("</tool_call>") != len(calls):
            raise ValueError("native tool closure did not match declared calls")
        if any(call["function"]["name"] not in body for call in calls):
            raise ValueError("native tool name dropped")
        lo = bisect_right(ends, span.start(1))
        hi = bisect_left(starts, span.end(2))
        stop = bisect_right(ends, span.start(2))
        if not 0 < lo <= stop < hi or not _STOPS.intersection(ids[stop:hi]):
            raise ValueError("assistant handoff is not a labeled generation stop")
        labels[lo:hi] = ids[lo:hi]
        for closer in re.finditer(r"</tool_call>", body):
            first = bisect_right(ends, span.start(1) + closer.start())
            last = bisect_left(starts, span.start(1) + closer.end())
            if first < lo or not first < last <= hi:
                raise ValueError("unlabeled tool-call closure")
        counts["assistant_tool_handoffs"] += len(calls)
        counts["supervised_tool_closures"] += len(calls)
        counts["assistant_turn_end"] += 1
        counts["assistant_terminal_eos"] += not calls
    active = [index for index, value in enumerate(labels) if value != -100]
    lead = active[0]
    tail = len(ids) - active[-1] - 1
    return (
        {
            "trajectory_id": f"openresearcher-{row['qid']:05d}",
            "qid": row["qid"],
            "seed": row["seed"],
            "input_ids": ids,
            "labels": labels,
        },
        counts,
        (lead, len(ids) - len(active) - lead - tail, len(active), tail),
    )


def _try_audit(row):
    try:
        return _audit(row)
    except (TypeError, ValueError) as err:
        return str(err)


def _percentiles(values):
    cuts = quantiles(values, n=100, method="inclusive")
    return {
        "min": min(values),
        "p25": cuts[24],
        "p50": cuts[49],
        "p75": cuts[74],
        "p90": cuts[89],
        "p95": cuts[94],
        "max": max(values),
    }


def _write_panel(directory, pools, rejected, args):
    from ..trainers.pack_plan import file_sha

    seen = set()
    buckets, token_stats, turn_counts = {}, [], []
    all_regions = [0, 0, 0, 0]
    accounting = Counter()
    for length, rows in pools.items():
        if len(rows) != args.retain:
            raise ValueError(f"need {args.retain} zero-miss natural {length} rows, got {len(rows)}")
        subdirectory = directory / str(length)
        subdirectory.mkdir()
        tokens, qids = [], []
        with gzip.open(
            subdirectory / "records.jsonl.gz", "wt", encoding="utf-8", compresslevel=3
        ) as stream:
            for data, counts, parts in rows:
                if data["qid"] in seen:
                    raise ValueError("one trajectory appeared in two cohorts")
                seen.add(data["qid"])
                stream.write(json.dumps(data, separators=(",", ":")) + "\n")
                qids.append(data["qid"])
                tokens.append(len(data["input_ids"]))
                turn_counts.append(counts["assistant_turn_end"])
                accounting.update(counts)
                all_regions = [x + y for x, y in zip(all_regions, parts, strict=True)]
        buckets[length] = {"qids": qids, "length": _percentiles(tokens), "actual_tokens": tokens}
        token_stats.extend(tokens)
    parts = ("leading_prefix", "internal_gap", "active_loss", "suffix_non_loss")
    stats = {
        "dataset": "OpenResearcher/OpenResearcher-Dataset",
        "revision": args.revision,
        "scope": "untruncated native trajectories matched by model-specific length",
        "checkpoint": str(args.checkpoint),
        "tokenizer": args.family,
        "native_model_context": args.native_context,
        "context_extrapolation_for_timing": args.timing_only_context_extrapolation,
        "candidate_sha256": file_sha(args.candidates),
        "trajectories": len(seen),
        "total_tokens": sum(token_stats),
        "length": _percentiles(token_stats),
        "assistant_turns": _percentiles(turn_counts),
        "label_audit": {"missing_supervision": 0, "markers": dict(accounting)},
        "rejected_candidates": dict(rejected),
        "cohorts": buckets,
        **{
            f"{name}_frac": val / sum(token_stats)
            for name, val in zip(parts, all_regions, strict=True)
        },
    }
    (directory / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def tokenize(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    model = json.loads((args.checkpoint / "config.json").read_text())
    args.native_context = model["max_position_embeddings"]
    pools = {n: [] for n in args.lengths}
    rejected = Counter()
    candidates = records([args.candidates])
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_setup, initargs=(args.checkpoint, args.family)
    ) as pool:
        while chunk := list(islice(candidates, 48)):
            for item in pool.map(_try_audit, chunk, chunksize=2):
                if isinstance(item, str):
                    rejected[item] += 1
                    continue
                record, _, _ = item
                size = len(record["input_ids"])
                if size > args.native_context and not args.timing_only_context_extrapolation:
                    rejected["above_native_context"] += 1
                    continue
                for length, chosen in pools.items():
                    if abs(size - length) <= length * 0.1:
                        chosen.append(item)
                        chosen.sort(
                            key=lambda x: (abs(len(x[0]["input_ids"]) - length), x[0]["qid"])
                        )
                        del chosen[args.retain :]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=args.out.name + "-") as scratch:
        directory = Path(scratch) / "complete"
        directory.mkdir()
        stats = _write_panel(directory, pools, rejected, args)
        directory.rename(args.out)
    print(json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    pick = sub.add_parser("select")
    pick.add_argument("--source", type=Path, required=True)
    pick.add_argument("--out", type=Path, required=True)
    encode = sub.add_parser("tokenize")
    encode.add_argument("--family", choices=ROLE_SPANS, required=True)
    encode.add_argument("--revision", help="Source dataset revision")
    encode.add_argument("--checkpoint", type=Path, required=True)
    encode.add_argument("--candidates", type=Path, required=True)
    encode.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, required=True)
    encode.add_argument("--out", type=Path, required=True)
    encode.add_argument("--workers", type=int, default=8)
    encode.add_argument("--retain", type=int, default=12)
    encode.add_argument("--timing-only-context-extrapolation", action="store_true")
    args = parser.parse_args()
    if args.task == "select":
        select(args.source, args.out)
    else:
        tokenize(args)


if __name__ == "__main__":
    main()

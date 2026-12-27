"""Encode OpenResearcher with the official DeepSeek-V4.1-Flash template."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def reply_ranges(ids, assistant, think, eos, turns):
    """Half-open query ranges predicting assistant text, tool calls and EOS."""
    starts = [i for i, t in enumerate(ids) if t == assistant]
    ends = [i for i, t in enumerate(ids) if t == eos]
    if len(starts) != turns or len(ends) != turns:
        raise ValueError("Unmatched assistant boundary")
    spans = []
    for start, end in zip(starts, ends, strict=True):
        if ids[start + 1] != think or end <= start + 1 or (spans and start <= spans[-1][1]):
            raise ValueError("Malformed assistant header or end of sequence")
        spans.append((start + 1, end))
    return spans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=144)
    args = p.parse_args()
    from transformers import PreTrainedTokenizerFast

    sys.path.insert(0, str(args.model / "encoding"))
    import encoding

    tok = PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True)
    header = tok.convert_tokens_to_ids("<｜Assistant｜>")
    think = tok.convert_tokens_to_ids("<think>")
    eos = tok.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    records = []
    rejected = {}
    with gzip.open(args.data, "rt") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            qid = row["qid"]
            if qid in seen:
                continue
            messages = row["messages"]
            assert messages[0]["role"] == "system"
            messages[0]["tools"] = row["tools"]
            count = sum(x["role"] == "assistant" for x in messages)
            try:
                prompt = encoding.encode_messages(
                    messages, thinking_mode="thinking", drop_thinking=False
                )
                ids = encoding.tokenize_prompt(prompt, tok)
                ranges = reply_ranges(ids, header, think, eos, count)
            except (ValueError, AssertionError, TypeError, KeyError) as exc:
                key = type(exc).__name__
                rejected[key] = rejected.get(key, 0) + 1
                continue
            if len(ids) < 8193 or len(ranges) < 2:
                rejected["short"] = rejected.get("short", 0) + 1
                continue
            seen.add(qid)
            ids = np.asarray(ids, dtype=np.int32)
            key = f"{i:06d}"
            np.save(args.out / (key + ".npy"), ids, allow_pickle=False)
            records.append(
                dict(
                    key=key,
                    qid=qid,
                    seed=row["seed"],
                    n=len(ids),
                    spans=ranges,
                    sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                )
            )
            if len(records) % 8 == 0:
                print("encoded", len(records), "out of", i + 1, flush=True)
            if len(records) >= args.limit:
                break
    counts = {n: sum(r["n"] > n for r in records) for n in (8192, 16384, 32768, 65536)}
    print("retained", counts, "skips", rejected, flush=True)
    assert len(records) >= 8
    metadata = {
        "data": args.data.name,
        "model": args.model.name,
        "special_ids": [header, think, eos],
        "ranges": "query [a,b) predicts tokens [a+1,b+1)",
        "source_hash": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "counts": counts,
        "skips": rejected,
        "records": records,
    }
    path = args.out / "manifest.json"
    path.with_suffix(".tmp").write_text(json.dumps(metadata))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()

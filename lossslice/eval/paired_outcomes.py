"""Compare task outcomes on matched question or issue IDs."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean, median


def audit_tool(fn, turn):
    """Schema validity differs from successful execution or a nonempty search."""
    name = fn.get("name")
    result = dict(name=name, turn=turn, parsed=False)
    try:
        obj = json.loads(fn["arguments"])
    except (ValueError, TypeError, KeyError):
        return result
    if not isinstance(obj, dict):
        return result
    if name == "search" and isinstance(obj.get("query"), str):
        q = " ".join(obj["query"].casefold().split())
        result.update(parsed=True, query_sha256=sha256(q.encode()).hexdigest())
    if name == "open" and isinstance(obj.get("docid"), str) and type(obj.get("offset", 0)) is int:
        result.update(parsed=True)
    if name == "find" and isinstance(obj.get("docid"), str) and isinstance(obj.get("pattern"), str):
        result.update(parsed=True)
    return result


def seal(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs) or not pairs:
        raise ValueError("missing or duplicate outcomes")
    keys = sorted(mapping)
    if any(type(mapping[k]) is not bool for k in keys):
        raise ValueError("non-binary outcome")
    wins = sum(mapping.values())
    bits = sum(int(mapping[k]) << i for i, k in enumerate(keys))
    return dict(
        n=len(pairs),
        correct=wins,
        accuracy=wins / len(keys),
        correct_mask_hex=hex(bits),
        ordered_keys_sha256=sha256(json.dumps(keys).encode()).hexdigest(),
    )


def paired(first, second):
    """Exact conditional two-sided McNemar. Include all completed questions."""
    if not (
        first["n"] == second["n"] and first["ordered_keys_sha256"] == second["ordered_keys_sha256"]
    ):
        raise ValueError("task sets differ")
    n = first["n"]
    a, b = [int(row["correct_mask_hex"], 16) for row in (first, second)]
    for v, r in [(a, first), (b, second)]:
        if v.bit_length() > n or v < 0 or v.bit_count() != r["correct"]:
            raise ValueError("invalid correctness mask")
    one, two = (a & ~b).bit_count(), (b & ~a).bit_count()
    dif = one + two
    p = min(1.0, 2 * sum(math.comb(dif, k) for k in range(min(one, two) + 1)) / (1 << dif))
    return dict(
        first_only=one,
        second_only=two,
        both=(a & b).bit_count(),
        neither=n - (a | b).bit_count(),
        second_minus_first_pp=100 * (two - one) / n,
        discordant=dif,
        mcnemar_p_two_sided=p,
    )


def bcp(raw):
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 830 or any(r.get("failure_reason") and r["correct"] is None for r in rows):
        raise ValueError("requires the full 830-question graded panel")
    stats = seal([(str(r["qid"]), r["correct"]) for r in rows])
    calls = [t for r in rows for t in r["tool_calls"]]
    stats.update(
        mean_turns=mean(r["num_turns"] for r in rows),
        median_turns=median(r["num_turns"] for r in rows),
        fallback_final=sum(bool(r.get("fallback_final")) for r in rows),
        empty_final=sum(not r.get("answer", "").strip() for r in rows),
        verdict_counts=dict(Counter(r["judge_verdict"] for r in rows)),
        tool_users=sum(bool(r["tool_calls"]) for r in rows),
        calls=len(calls),
        executed_ok=sum(c["ok"] for c in calls),
    )
    if all("parsed" in t for t in calls):
        queries = [
            [t["query_sha256"] for t in r["tool_calls"] if "query_sha256" in t] for r in rows
        ]
        parsed = sum(t["parsed"] for t in calls)
        num = sum(map(len, queries))
        repeats = sum(len(q) - len(set(q)) for q in queries)
        turns = [len({t["turn"] for t in r["tool_calls"] if t["name"] == "search"}) for r in rows]
        stats.update(
            parsed=parsed,
            valid_schema_fraction=parsed / len(calls) if calls else None,
            mean_search_turns=mean(turns),
            search_query_count=num,
            repeated_searches=repeats,
            query_repeat_rate=repeats / num if num else None,
        )
    return stats


def swe(raw):
    s = json.loads(raw)
    # Mirrors the official score, including empty predictions in the denominator.
    cols = ("resolved_ids", "unresolved_ids", "empty_patch_ids", "error_ids")
    p = [(key, label == "resolved_ids") for label in cols for key in s[label]]
    if len(p) != 500 or s["total_instances"] != 500:
        raise ValueError("incomplete Verified evaluation")
    return {**seal(p), **{label: len(s[label]) for label in cols}}


def compare_cases(cases):
    if len(cases) < 2:
        raise ValueError("at least two arms")
    return {f"{a}/{b}": paired(cases[a], cases[b]) for a, b in combinations(cases, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["swe", "bcp", "compare"])
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    if args.kind == "compare":
        cases = {
            name: json.loads(Path(path).read_text())
            for name, path in (arg.split("=", 1) for arg in args.files)
        }
        result = dict(arms=cases, paired=compare_cases(cases))
    else:
        (filename,) = args.files
        raw = Path(filename).read_bytes()
        result = (swe if args.kind == "swe" else bcp)(raw)
        result["sha256"] = sha256(raw).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

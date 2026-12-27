"""Evaluate BrowseComp-Plus with the frozen local tools and rubric."""

import argparse
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep

from lossslice.eval.grading import rubric_template
from lossslice.eval.paired_outcomes import audit_tool

from .search_tools import TOOLS, complete, read_tool


def grade(record, question, template, endpoint, model):
    row = dict(record)
    if not row["answer"]:
        row.update(correct=False, judge_verdict="no_final_answer", failure_reason="no_final_answer")
        return row
    prompt = template.format(
        question=question["query"], response=row["answer"], correct_answer=question["answer"]
    )
    request = {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    issues = []
    start = perf_counter()
    for attempt in range(3):
        try:
            msg = complete(endpoint, request)["choices"][0]["message"]["content"] or ""
            found = re.findall(r"(?im)^\s*\*{0,2}correct\*{0,2}:\*{0,2}\s*(yes|no)\b", msg)
            if found:
                verdict = found[-1].lower()
                row.update(correct=verdict == "yes", judge_verdict=verdict, failure_reason=None)
                row["judge_elapsed_s"] = perf_counter() - start
                return row
            issues.append("judge_parse_error")
            request["max_tokens"] = 1024
        except (OSError, ValueError, KeyError, IndexError) as error:
            issues.append(type(error).__name__)
        if attempt < 2:
            sleep(1)
    row.update(correct=None, judge_verdict="judge_infrastructure_error", failure_reason=issues[-1])
    row["judge_attempts"] = issues
    row["judge_elapsed_s"] = perf_counter() - start
    return row


def run_one(q, args, template):
    t0 = perf_counter()
    msgs = [
        {
            "role": "system",
            "content": (
                "You answer questions using the local document collection. Use "
                "search and open to verify evidence, then provide a short final "
                "answer."
            ),
        },
        {"role": "user", "content": q["query"]},
    ]
    record = {
        "qid": q["query_id"],
        "num_turns": 0,
        "prompt_tokens": 0,
        "gen_tokens": 0,
        "tool_calls": [],
        "retrieved_docids": [],
        "answer": "",
        "failure_reason": None,
        "correct": None,
        "judge_verdict": None,
    }
    try:
        retried_empty = False
        with sqlite3.connect(f"file:{args.index.resolve()}?mode=ro", uri=True) as db:
            for _ in range(args.turns):
                out = complete(
                    args.actor,
                    {
                        "model": args.actor_model,
                        "messages": msgs,
                        "tools": TOOLS,
                        "temperature": 0,
                        "max_tokens": 512,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                record["num_turns"] += 1
                record["prompt_tokens"] += out["usage"]["prompt_tokens"]
                record["gen_tokens"] += out["usage"]["completion_tokens"]
                msg = out["choices"][0]["message"]
                raw = msg.get("tool_calls", [])
                if not raw:
                    record["answer"] = (msg.get("content", "") or "").strip()
                    if record["answer"]:
                        break
                    if not retried_empty:
                        retried_empty = True
                        msgs.append(
                            {
                                "role": "user",
                                "content": (
                                    "Continue from the tool result. Open relevant documents "
                                    "if needed, or answer concisely."
                                ),
                            }
                        )
                        continue
                    break
                msgs.append(msg)
                for step in raw:
                    fn = step["function"]
                    info = audit_tool(fn, record["num_turns"])
                    try:
                        ans = read_tool(db, fn, args.dense_endpoint)
                        ok = not (isinstance(ans, dict) and "error" in ans)
                        marker = {**info, "ok": ok}
                        if isinstance(ans, list):
                            marker["hits"] = len(ans)
                            marker["docids"] = [d["docid"] for d in ans]
                            record["retrieved_docids"].extend(marker["docids"])
                            tool_text = "Search results:\n" + "\n".join(
                                f"Document {d['docid']}: {d['excerpt']}" for d in ans
                            )
                            if not ans:
                                tool_text = "No matching documents. Try different search terms."
                        else:
                            tool_text = (
                                ans.get("text")
                                if "text" in ans
                                else json.dumps(ans, ensure_ascii=False)
                            )
                        record["tool_calls"].append(marker)
                    except (ValueError, KeyError, sqlite3.Error) as exc:
                        tool_text = f"The tool returned an error: {type(exc).__name__}"
                        record["tool_calls"].append({**info, "ok": False})
                    msgs.append({"role": "tool", "tool_call_id": step["id"], "content": tool_text})
        if not record["answer"]:
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        "Stop calling tools. Give your best short final answer based on "
                        "the evidence already available."
                    ),
                }
            )
            final = complete(
                args.actor,
                {
                    "model": args.actor_model,
                    "messages": msgs,
                    "temperature": 0,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            record["num_turns"] += 1
            record["prompt_tokens"] += final["usage"]["prompt_tokens"]
            record["gen_tokens"] += final["usage"]["completion_tokens"]
            record["answer"] = (final["choices"][0]["message"].get("content") or "").strip()
            record["fallback_final"] = True
        record = grade(record, q, template, args.judge, args.judge_model)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        record["failure_reason"] = type(exc).__name__
    record["retrieved_docids"] = list(dict.fromkeys(record["retrieved_docids"]))
    record["wall_s"] = perf_counter() - t0
    return record


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--index", type=Path)
    cli.add_argument("--official-grader", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dense-endpoint")
    cli.add_argument("--actor")
    cli.add_argument("--actor-model", default="Gemma4-E4B-Base")
    cli.add_argument("--judge-model", default="Qwen3-32B-judge")
    cli.add_argument("--answers", type=Path)
    cli.add_argument("--judge", required=True)
    cli.add_argument("--turns", type=int, default=12)
    cli.add_argument("--limit", type=int, default=830)
    cli.add_argument("--parallel", type=int, default=12)
    args = cli.parse_args()
    template = rubric_template(args.official_grader)
    questions = [json.loads(s) for s in args.data.read_text().splitlines()][: args.limit]
    if len(questions) != args.limit or len({q["query_id"] for q in questions}) != args.limit:
        raise ValueError("incomplete or duplicate fixed panel")
    if args.answers:
        archived = [json.loads(line) for line in args.answers.read_text().splitlines()]
        answers = {str(row["qid"]): row for row in archived}
        if len(answers) != len(archived) or any(
            str(q["query_id"]) not in answers for q in questions
        ):
            raise ValueError("archived answers do not cover the selected cohort")

        def evaluate(q):
            return grade(answers[str(q["query_id"])], q, template, args.judge, args.judge_model)
    else:
        if not all((args.actor, args.index, args.dense_endpoint)):
            cli.error("generation requires --actor, --index and --dense-endpoint")

        def evaluate(q):
            return run_one(q, args, template)

    rows = []
    with (
        args.out.open("x", buffering=1) as f,
        ThreadPoolExecutor(max_workers=args.parallel) as pool,
    ):
        for r in pool.map(evaluate, questions):
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "total": len(rows),
        "tool_users": sum(any(t["ok"] for t in r["tool_calls"]) for r in rows),
        "judged": sum(r["judge_verdict"] in {"yes", "no"} for r in rows),
        "infrastructure_errors": sum(r["correct"] is None for r in rows),
        "correct": sum(r["correct"] is True for r in rows),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if summary["infrastructure_errors"] or summary["judged"] == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

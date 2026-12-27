"""Compare two browser endpoints on the same frozen public questions."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

QUESTIONS = (
    "Leonardo da Vinci biography painter Florence",
    "Apollo 11 Moon landing July 1969 Neil Armstrong",
    "Marie Curie Nobel Prizes radium polonium",
    "When did the Islamic Golden Age House of Wisdom in Baghdad begin",
    "Who was the first woman to graduate from a medical school in the United States",
    "History of the Lisbon earthquake of 1755 and geological consequences",
    "Who wrote the novel the Three Body Problem and how was it first published",
    "Largest independent bookstore in Portland Oregon Powell's City of Books",
    "Which architect designed the Sydney Opera House and which year did it open",
    "How does the Haber-Bosch industrial process synthesize ammonia",
    "Which constellation contains the star Betelgeuse and why does it dim",
    "What treaty established international protections for wetlands in 1971",
    "Life of Ada Lovelace, author of notes on the Analytical Engine",
    "Where were the first public Olympic Games held after the Second World War",
    "What was the first discovered pulsar and who discovered it",
    "Difference between Canadian Arctic and Norwegian Svalbard polar bears",
)


def fetch(base: str, question: str) -> dict:
    payload = json.dumps({"query": question, "topn": 5}).encode()
    req = Request(base + "/search", payload, {"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(req, timeout=240) as reply:
        data = json.load(reply)
    results = data["results"]
    if len(results) != 5:
        raise ValueError(f"{base} returned {len(results)} results")
    return {
        "urls": [row["url"] for row in results],
        "wall_s": perf_counter() - start,
        "phases": data.get("timing"),
    }


def main() -> None:
    pa = argparse.ArgumentParser()
    pa.add_argument("--endpoint", required=True)
    pa.add_argument("--reference", type=Path)
    pa.add_argument("--questions", type=Path)
    pa.add_argument("--out", type=Path, required=True)
    args = pa.parse_args()
    truth = json.loads(args.reference.read_text())["rows"] if args.reference else None
    rows = []
    questions = json.loads(args.questions.read_text()) if args.questions else QUESTIONS
    if not questions or not all(
        isinstance(question, str) and question.strip() for question in questions
    ):
        raise ValueError("the question panel must contain nonempty query strings")
    if truth is not None and len(truth) != len(questions):
        raise ValueError("reference and candidate panel lengths differ")
    for i, question in enumerate(questions):
        result = {"query": question, **fetch(args.endpoint, question)}
        if truth:
            expected = truth[i]
            if expected["query"] != question:
                raise ValueError("reference questions were reordered")
            shared = Counter(result["urls"]) & Counter(expected["urls"])
            result["recall@5"] = sum(shared.values()) / 5
            result["ordered_match"] = result["urls"] == expected["urls"]
        rows.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "urls"}), flush=True)
    summary = {
        "questions": len(rows),
        "median_wall_s": median(x["wall_s"] for x in rows),
        "rows": rows,
    }
    if truth:
        summary.update(
            {
                "mean_recall@5": sum(x["recall@5"] for x in rows) / len(rows),
                "ordered_matches": sum(x["ordered_match"] for x in rows),
            }
        )
    with args.out.open("x") as file:
        json.dump(summary, file, indent=2)


if __name__ == "__main__":
    main()

"""Prepare frozen OpenResearcher prompts and native tools for the veRL recipe."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import yaml

SPLIT_COUNTS = {"train": 1000, "dev": 128}
TOOL_NAMES = {"browser.search", "browser.open", "browser.find"}
INTEGRATION = "lossslice.integrations.openresearcher"
AGENT = "openresearcher"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_rows(path: Path, count: int) -> tuple[list[dict], set[int]]:
    rows, qids = [], set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            source = json.loads(line)
            qid, question, answer = source["qid"], source["question"], source["answer"]
            if qid in qids or not question.strip() or not answer.strip():
                raise ValueError(f"duplicate or empty frozen example: {path.name}, qid {qid}")
            qids.add(qid)
            rows.append(
                {
                    "data_source": "OpenResearcher_1k",
                    "prompt": [{"role": "user", "content": question}],
                    "agent_name": AGENT,
                    "reward_model": {"style": "rule", "ground_truth": answer},
                    "extra_info": {"qid": qid, "question": question},
                }
            )
    if len(rows) != count:
        raise ValueError(f"{path.name} must contain {count} unique examples")
    return rows, qids


def prepare(source: Path, teacher: Path, output: Path) -> None:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = source / "dataset_stats.json"
    reference = json.loads(metadata.read_text()) if metadata.is_file() else {}
    if reference.get("eval_overlap_exclusions"):
        raise ValueError("remove training questions shared with evaluation")
    with gzip.open(teacher, "rt", encoding="utf-8") as stream:
        schemas = json.loads(next(stream))["tools"]
    if {s["function"]["name"] for s in schemas} != TOOL_NAMES or len(schemas) != len(TOOL_NAMES):
        raise ValueError("the teacher does not contain the three native browser tools")
    declarations = {
        "tools": [
            {
                "class_name": f"{INTEGRATION}.OpenResearcherTool",
                "config": {"type": "native"},
                "tool_schema": schema,
            }
            for schema in schemas
        ]
    }
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir(mode=0o700)
        seen = set()
        for split, count in SPLIT_COUNTS.items():
            raw = source / f"{split}.jsonl"
            if f"{split}_sha256" in reference and digest(raw) != reference[f"{split}_sha256"]:
                raise ValueError(f"frozen {split} SHA-256 mismatch")
            rows, qids = prompt_rows(raw, count)
            if seen & qids:
                raise ValueError("the frozen QA splits overlap")
            seen.update(qids)
            parquet.write_table(arrow.Table.from_pylist(rows), staging / f"{split}.parquet")
        (staging / "tools.yaml").write_text(
            yaml.safe_dump(declarations, allow_unicode=True, sort_keys=False)
        )
        (staging / "agent.yaml").write_text(
            yaml.safe_dump([{"name": AGENT, "_target_": f"{INTEGRATION}.OpenResearcherLoop"}])
        )
        stats = {
            "source": {split: digest(source / f"{split}.jsonl") for split in SPLIT_COUNTS},
            "train_qids": SPLIT_COUNTS["train"],
            "dev_qids": SPLIT_COUNTS["dev"],
            "files": {artifact.name: digest(artifact) for artifact in sorted(staging.iterdir())},
        }
        (staging / "prepared_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "teacher", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    prepare(args.source, args.teacher, args.output)


if __name__ == "__main__":
    main()

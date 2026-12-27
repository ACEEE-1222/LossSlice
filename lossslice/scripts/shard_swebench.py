"""Divide SWE-agent inputs across replicas and merge predictions in panel order."""

import argparse
import json
import re
from pathlib import Path

CASE_ID = re.compile(r"[A-Za-z0-9_.-]+")
MODEL = {
    "per_instance_call_limit": 75,
    "temperature": 0.0,
    "max_input_tokens": 65536,
    "completion_kwargs": {"max_tokens": 2048},
}


def ids(instances):
    names = [row["instance_id"] for row in instances]
    if any(not CASE_ID.fullmatch(name) or name in {".", ".."} for name in names):
        raise ValueError("invalid SWE-bench instance ID")
    if len(names) != len(set(names)):
        raise ValueError("duplicate SWE-bench instance ID")
    return names


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def prepare(instances, output, endpoints):
    panel = json.loads(instances.read_text())
    names = ids(panel)
    if not 1 <= len(endpoints) <= len(names):
        raise ValueError("provide one endpoint per nonempty shard")
    output.mkdir(parents=True, exist_ok=False)
    for index, url in enumerate(endpoints):
        shard = output / f"replica-{index}"
        shard.mkdir()
        write_json(shard / "instances.json", panel[index :: len(endpoints)])
        write_json(shard / "endpoint.json", {"agent": {"model": {**MODEL, "api_base": url}}})
    write_json(output / "panel.json", {"ids": names, "replicas": len(endpoints)})


def predictions(shard, expected):
    """Keep empty patches in the denominator of the official evaluation."""
    rows = {}
    for path in sorted((shard / "trajectories").glob("*/*.pred")):
        case = path.parent.name
        row = json.loads(path.read_text())
        if case not in expected or case in rows or row["instance_id"] != case:
            raise ValueError(f"unexpected prediction for {case} in {shard}")
        row["model_patch"] = row["model_patch"] or ""
        rows[case] = row
    if missing := expected - rows.keys():
        raise ValueError(f"{shard} is missing {len(missing)} predictions")
    return rows


def merge(output):
    plan = json.loads((output / "panel.json").read_text())
    count = plan["replicas"]
    rows = {}
    for index in range(count):
        shard = output / f"replica-{index}"
        expected = set(plan["ids"][index::count])
        rows.update(predictions(shard, expected))
    write_json(output / "preds.json", {key: rows[key] for key in plan["ids"]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    split = commands.add_parser("prepare")
    split.add_argument("--instances", type=Path, required=True)
    split.add_argument("--endpoints", nargs="+", required=True)
    split.add_argument("--out", type=Path, required=True)
    commands.add_parser("merge").add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.instances, args.out, args.endpoints)
    else:
        merge(args.out)


if __name__ == "__main__":
    main()

"""Frozen case selection and paired scoring for an external isolated judge."""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Protocol:
    name: str
    revision: str
    cases: tuple[str, ...]
    metadata: dict


def load_protocol(directory: Path | None = None, name: str = "swe-lite") -> Protocol:
    """Read frozen manifests from a directory or LOSSLICE_PROTOCOL_DIR."""
    if directory is None:
        env = os.environ.get("LOSSLICE_PROTOCOL_DIR")
        if not env:
            raise ValueError("supply the manifest directory or set LOSSLICE_PROTOCOL_DIR")
        directory = Path(env)
    if name == "swe-lite":
        control = json.loads((directory / "lite_cpu_controls.json").read_text())
        frozen = json.loads((directory / "lite_scoring_set.json").read_text())
        same_revision = frozen["dataset_revision"] == control["dataset_revision"]
        if not same_revision or not frozen["frozen_before_model_scoring"]:
            raise ValueError("frozen SWE revision or selection mismatch")
        cases = {r["instance_id"]: r for r in frozen["cases"]}
        checks = {r["instance"]: r for r in control["eligible_author_controls"]}
        for ident, case in cases.items():
            if case["image"] != checks[ident]["image"] or "@sha256:" not in case["image"]:
                raise ValueError("case has no matched immutable judge image")
        return Protocol(
            name,
            frozen["dataset_revision"],
            tuple(cases),
            {"cases": cases, "controls": checks, "network": control["network"]},
        )
    if name != "humanevalfix":
        raise ValueError("unknown coding protocol")
    sel = json.loads((directory / "selection.json").read_text())
    if set(sel["pilot"]) & set(sel["formal"]):
        raise ValueError("pilot and formal cases overlap")
    return Protocol(name, sel["release"]["revision"], tuple(sel["formal"]), sel)


def paired_table(protocol: Protocol, full: dict[str, bool], sliced: dict[str, bool]) -> dict:
    if set(protocol.cases) != set(full) or full.keys() != sliced.keys():
        raise ValueError("both arms must score exactly the frozen case IDs")
    counts = [[0, 0], [0, 0]]
    for case in protocol.cases:
        a, b = full[case], sliced[case]
        if type(a) is not bool or type(b) is not bool:
            raise ValueError("an infrastructure failure needs a verdict before pairing")
        counts[int(a)][int(b)] += 1
    return {"full_rows_sliced_columns_fail_pass": counts, "revision": protocol.revision}


def score_pair(
    protocol: Protocol,
    full: dict,
    sliced: dict,
    isolated_judge: Callable[[Protocol, str, object], bool],
) -> dict:
    """Delegate execution to the frozen judge. Pair its case-keyed boolean verdicts."""
    if set(full) != set(protocol.cases) or full.keys() != sliced.keys():
        raise ValueError("predictions must match both frozen case lists")

    def judge(answers: dict) -> dict:
        return {k: isolated_judge(protocol, k, answers[k]) for k in protocol.cases}

    return paired_table(protocol, judge(full), judge(sliced))

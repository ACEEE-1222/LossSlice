"""Compare dense and sliced gradients at a fixed checkpoint."""

import argparse
from pathlib import Path

from ..config import load_experiment
from ..eval.parity_gate import run_gate
from ..trainers.telemetry import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--report", type=Path, help="Combined JSON report for run_moe")
    args = parser.parse_args()
    results = run_gate(load_experiment(args.config))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, results)
    if any(row["exact_required"] and not row["passed"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

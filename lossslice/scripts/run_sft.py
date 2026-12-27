"""Train with a supervised fine-tuning configuration."""

import argparse

from ..config import load_experiment
from ..trainers.sft import run_sft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_sft(load_experiment(args.config))


if __name__ == "__main__":
    main()

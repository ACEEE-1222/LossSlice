"""Train on frozen GRPO or PPO rollouts."""

import argparse

from ..config import load_experiment
from ..trainers.rl import run_rl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_rl(load_experiment(args.config))


if __name__ == "__main__":
    main()

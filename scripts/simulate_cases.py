# Author: Rajib Dash
"""Write simulated drive tests with known causes, to try the training code.

    python scripts/simulate_cases.py train.jsonl 400 --seed 1
"""
from __future__ import annotations

import argparse
import json

from ran_rca.training.simulate import simulate_cases


def main() -> None:
    """Write the file named on the command line."""
    parser = argparse.ArgumentParser(description="Write simulated drive tests with known causes.")
    parser.add_argument("target", help="case file to write")
    parser.add_argument("count", type=int, help="number of cases")
    parser.add_argument("--seed", type=int, default=0, help="use different seeds for training and test")
    args = parser.parse_args()
    with open(args.target, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(case) + "\n" for case in simulate_cases(args.count, args.seed))


if __name__ == "__main__":
    main()

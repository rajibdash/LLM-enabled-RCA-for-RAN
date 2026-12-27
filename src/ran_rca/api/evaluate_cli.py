# Author: Rajib Dash
"""Command-line interface for measuring accuracy on labeled cases."""
from __future__ import annotations

import argparse
import json
import sys

from ran_rca.api.cli import add_engine_options, read_engine_options, use_utf8
from ran_rca.evaluation.benchmark import evaluate, load_cases


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the process exit code."""
    use_utf8()
    parser = argparse.ArgumentParser(
        prog="rca-evaluate",
        description="Compare the pipeline's diagnoses with known root causes.",
    )
    parser.add_argument("cases", help="JSON Lines file with 'label' and 'records' on each line.")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    add_engine_options(parser)
    args = parser.parse_args(argv)

    config, engine = read_engine_options(parser, args)
    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read {args.cases}: {exc}")

    result = evaluate(cases, engine, config.scoring)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(f"Cases:     {result['cases']}")
    print(f"Accuracy:  {result['accuracy']:.3f}")
    print(f"Macro-F1:  {result['macro_f1']:.3f}")
    print(f"Verified:  {result['verified']}")
    print(f"Undecided: {result['undecided']}")
    if result["healthy_cases"]:
        alarms = result["false_alarms"]
        causes = ", ".join(f"{code}: {count}" for code, count in alarms.items())
        total = f"{sum(alarms.values())} of {result['healthy_cases']} healthy cases"
        print(f"False alarms: {total}" + (f" ({causes})" if causes else ""))
    print("Accuracy by cause:")
    for code, value in result["accuracy_by_cause"].items():
        print(f"  {code}: {value:.3f}")
    for item in result["wrong"]:
        print(f"Wrong: {item['id']} is {item['label']}, predicted {item['predicted']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

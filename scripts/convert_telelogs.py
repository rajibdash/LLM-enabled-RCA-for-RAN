# Author: Rajib Dash
"""Convert a TeleLogs file into cases for ``rca-evaluate``.

    python scripts/convert_telelogs.py test.json cases.jsonl
    rca-evaluate cases.jsonl

Request access to the dataset first. Its authors ask not to share it, so do
not add the files or the converted cases to this repository.
"""
from __future__ import annotations

import argparse
import json
import sys

from ran_rca.evaluation.telelogs import convert_file


def main() -> int:
    """Convert the file named on the command line."""
    parser = argparse.ArgumentParser(description="Convert TeleLogs questions into labeled cases.")
    parser.add_argument("source", help="TeleLogs file, such as test.json")
    parser.add_argument("target", help="case file to write")
    parser.add_argument("--question-key", default="question", help="name of the field with the question")
    parser.add_argument("--answer-key", default="answer", help="name of the field with the answer")
    args = parser.parse_args()
    try:
        cases = convert_file(args.source, args.question_key, args.answer_key)
        with open(args.target, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(case) + "\n" for case in cases)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {len(cases)} cases to {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

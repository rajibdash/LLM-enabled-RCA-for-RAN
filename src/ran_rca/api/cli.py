# Author: Rajib Dash
"""Command-line interface for the RCA pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from ran_rca.api.pipeline import run_pipeline
from ran_rca.reasoning.engine import ReasoningEngine


def _load_records(path: str) -> List[Dict[str, Any]]:
    """Read raw records from a JSON file.

    Accepts either a list of records or an object with a ``records`` list.
    """
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("records", [])
    return data


def main(argv: List[str] | None = None) -> int:
    """Run the command line and return the process exit code.

    ``argv`` defaults to the arguments given on the command line; tests pass
    their own list instead.
    """
    parser = argparse.ArgumentParser(
        prog="rca-pipeline",
        description="Run the evidence-grounded telecom RCA pipeline over a JSON evidence file.",
    )
    parser.add_argument(
        "input",
        help="Path to a JSON file containing a list of raw telemetry records "
        "(or an object with a 'records' key).",
    )
    parser.add_argument(
        "--incident-id",
        default="incident-cli",
        help="Identifier to attach to the resulting RCAResult.",
    )
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Follow the paper's decision path: run the checks in order and "
        "stop at the first positive one.",
    )
    args = parser.parse_args(argv)

    records = _load_records(args.input)
    result = run_pipeline(records, incident_id=args.incident_id, engine=ReasoningEngine(ordered=args.ordered))
    print(result.explain())
    return 0


if __name__ == "__main__":
    sys.exit(main())

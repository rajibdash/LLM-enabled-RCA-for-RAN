# Author: Rajib Dash
"""Command-line interface for the RCA pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from ran_rca.api.pipeline import run_pipeline


def _load_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("records", [])
    return data


def main(argv: List[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

    records = _load_records(args.input)
    result = run_pipeline(records, incident_id=args.incident_id)
    print(result.explain())
    return 0


if __name__ == "__main__":
    sys.exit(main())

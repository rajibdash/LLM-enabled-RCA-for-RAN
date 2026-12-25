# Author: Rajib Dash
"""Command-line interface for the RCA pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from ran_rca.api.config import PipelineConfig, load_config
from ran_rca.api.pipeline import run_incidents, run_pipeline
from ran_rca.common.models import RCAResult


def _load_records(path: str) -> list[dict[str, Any]]:
    """Read raw records from a JSON file.

    Accepts either a list of records or an object with a ``records`` list.
    Raises ``ValueError`` for anything else.
    """
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("records")
    if not isinstance(data, list):
        raise ValueError("expected a list of records, or an object with a 'records' list")
    return data


def main(argv: list[str] | None = None) -> int:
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
    parser.add_argument(
        "--combine",
        action="store_true",
        help="Treat all records as one incident instead of separating them by entity and time.",
    )
    parser.add_argument("--config", help="Path to a YAML settings file, such as configs/pipeline.yaml.")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    args = parser.parse_args(argv)

    # Report problems with the user's files as a short message, not a traceback.
    try:
        config = load_config(args.config) if args.config else PipelineConfig()
    except (OSError, ValueError) as exc:
        parser.error(f"cannot use settings file {args.config}: {exc}")
    try:
        records = _load_records(args.input)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read {args.input}: {exc}")

    config.ordered = config.ordered or args.ordered
    engine = config.build_engine()
    if args.combine:
        results = [run_pipeline(records, args.incident_id, engine, config.scoring)]
    else:
        results = run_incidents(records, args.incident_id, engine, config.scoring, config.time_window)

    if args.json:
        output = {"incidents": [result.to_dict() for result in results]}
        print(json.dumps(output, indent=2, ensure_ascii=False))
    else:
        # With no usable records, an empty result explains the situation.
        results = results or [RCAResult(incident_id=args.incident_id)]
        print("\n\n".join(result.explain() for result in results))
    return 0


if __name__ == "__main__":
    sys.exit(main())

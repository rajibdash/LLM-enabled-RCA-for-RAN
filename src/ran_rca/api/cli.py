# Author: Rajib Dash
"""Command-line interface for the RCA pipeline."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections.abc import Iterator
from typing import Any

from ran_rca.api.config import PipelineConfig, load_config
from ran_rca.api.live import LiveMonitor, follow
from ran_rca.api.pipeline import run_incidents, run_pipeline
from ran_rca.common.models import RCAResult
from ran_rca.ingestion.importer import import_file, load_mapping
from ran_rca.llm.client import ChatClient, load_llm_settings
from ran_rca.llm.text_search import load_text_search
from ran_rca.reasoning.engine import ReasoningEngine


def _load_records(path: str) -> list[dict[str, Any]]:
    """Read raw records from a file, or from standard input if ``path`` is ``-``.

    Accepts a list of records, an object with a ``records`` list, or JSON
    Lines with one record per line. Raises ``ValueError`` for anything else.
    """
    if path == "-":
        text = sys.stdin.read()
    else:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    try:
        data = json.loads(text)
    except ValueError:
        lines = [line for line in text.splitlines() if line.strip()]
        try:
            data = [json.loads(line) for line in lines]
        except ValueError:
            data = []
        # Report the first error if this is not JSON Lines either.
        if len(data) < 2 or not all(isinstance(item, dict) for item in data):
            raise
    if isinstance(data, dict) and "entity_id" in data:
        data = [data]
    if isinstance(data, dict):
        data = data.get("records")
    if not isinstance(data, list):
        raise ValueError("expected a list of records, or an object with a 'records' list")
    return data


def add_engine_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that control how causes are found."""
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Follow the paper's decision path: run the checks in order and "
        "stop at the first positive one.",
    )
    parser.add_argument("--config", help="Path to a YAML settings file, such as configs/pipeline.yaml.")
    parser.add_argument(
        "--knowledge", metavar="FOLDER", help="Search the .md and .txt files in this folder for each cause."
    )
    parser.add_argument(
        "--text-config",
        metavar="FILE",
        help="Compare texts by meaning with the embedding model described in this YAML file, such as "
        "configs/llm/text-search.yaml. The texts are sent to its base_url.",
    )
    parser.add_argument(
        "--llm-config",
        metavar="FILE",
        help="Also ask the language model described in this YAML file, such as "
        "configs/llm/default.yaml. The evidence is sent to its base_url.",
    )


def read_engine_options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[PipelineConfig, ReasoningEngine]:
    """Create the settings and engine from the options above. Problems with
    the user's files are shown as a short message, not a traceback."""
    try:
        config = load_config(args.config) if args.config else PipelineConfig()
    except (OSError, ValueError) as exc:
        parser.error(f"cannot use settings file {args.config}: {exc}")
    try:
        model = ChatClient(load_llm_settings(args.llm_config)) if args.llm_config else None
    except (OSError, ValueError) as exc:
        parser.error(f"cannot use model file {args.llm_config}: {exc}")
    try:
        text_search = load_text_search(args.text_config) if args.text_config else None
    except (OSError, ValueError) as exc:
        parser.error(f"cannot use text search file {args.text_config}: {exc}")
    config.ordered = config.ordered or args.ordered
    try:
        engine = config.build_engine(args.knowledge, model)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot use knowledge folder: {exc}")
    engine.text_search = text_search
    return config, engine


def _input_lines() -> Iterator[str]:
    """Yield lines from standard input as they arrive.

    Reads the file descriptor directly. If a thread is still waiting in
    ``sys.stdin`` when the program is stopped, Python aborts with an error.
    """
    try:
        descriptor = sys.stdin.fileno()
    except (OSError, ValueError):  # Not a real file, for example in tests.
        yield from sys.stdin
        return
    rest = b""
    while chunk := os.read(descriptor, 65536):
        *complete, rest = (rest + chunk).split(b"\n")
        for line in complete:
            yield line.decode("utf-8", errors="replace")
    if rest:
        yield rest.decode("utf-8", errors="replace")


def _follow_input(monitor: LiveMonitor, as_json: bool) -> int:
    """Print each changed diagnosis until the input ends or Ctrl+C."""
    try:
        for result in follow(_input_lines(), monitor):
            if as_json:
                print(json.dumps(result.to_dict(), ensure_ascii=False), flush=True)
            else:
                print(result.explain(), end="\n\n", flush=True)
    except KeyboardInterrupt:
        pass  # The usual way to stop a feed, not an error.
    return 0


def use_utf8() -> None:
    """Read and write UTF-8 everywhere. Windows would otherwise use another
    encoding for piped data and damage names such as "Zürich"."""
    for stream in (sys.stdin, sys.stdout):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the process exit code.

    ``argv`` defaults to the arguments given on the command line; tests pass
    their own list instead.
    """
    use_utf8()
    parser = argparse.ArgumentParser(
        prog="rca-pipeline",
        description="Run the evidence-grounded telecom RCA pipeline over a JSON evidence file.",
    )
    parser.add_argument(
        "input",
        help="Path to a JSON file containing a list of raw telemetry records "
        "(or an object with a 'records' key), a JSON Lines file, or - for standard input.",
    )
    parser.add_argument(
        "--incident-id",
        default="incident-cli",
        help="Identifier to attach to the resulting RCAResult.",
    )
    parser.add_argument(
        "--combine",
        action="store_true",
        help="Treat all records as one incident instead of separating them by entity and time.",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="Keep reading JSON Lines from standard input and report each time a diagnosis changes.",
    )
    parser.add_argument(
        "--mapping",
        metavar="FILE",
        help="Read a CSV or 3GPP XML export. This YAML file, such as "
        "configs/import/csv-example.yaml, says which column fills which field.",
    )
    add_engine_options(parser)
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    args = parser.parse_args(argv)

    if args.follow and args.input != "-":
        parser.error("--follow reads standard input, so use - as the input")
    if args.follow and (args.combine or args.llm_config):
        parser.error("--follow cannot be used with --combine or --llm-config")

    if args.mapping and args.input == "-":
        parser.error("--mapping needs a file, not standard input")

    config, engine = read_engine_options(parser, args)
    if args.follow:
        monitor = LiveMonitor(args.incident_id, engine, config.scoring, config.time_window)
        return _follow_input(monitor, args.json)
    try:
        mapping = load_mapping(args.mapping) if args.mapping else None
    except (OSError, ValueError) as exc:
        parser.error(f"cannot use mapping file {args.mapping}: {exc}")
    try:
        records = import_file(args.input, mapping) if mapping else _load_records(args.input)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read {args.input}: {exc}")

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

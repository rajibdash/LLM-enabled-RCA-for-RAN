# Author: Rajib Dash
"""Measure how well free-text tickets are understood.

    python scripts/evaluate_text_search.py configs/llm/text-search.yaml

Needs a running embedding model. For each part of the ticket file, it compares
the phrase search alone with the phrase search plus the search by meaning. An
answer is right if it is any of the causes that fit the ticket.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from ran_rca.api.pipeline import run_pipeline
from ran_rca.llm.text_search import load_text_search
from ran_rca.reasoning.engine import ReasoningEngine


def judge(engine: ReasoningEngine, ticket: dict) -> tuple[str, list[str]]:
    """Return whether the answer is right, wrong or missing, and the answer."""
    record = {"entity_id": "cell", "timestamp": 0, "type": "ticket", "description": ticket["text"]}
    found = [h.code for h in run_pipeline([record], engine=engine).ranked_hypotheses if h.code != "M0"]
    if not ticket["causes"]:
        return ("false alarm" if found else "right"), found
    if not found:
        return "missed", found
    return ("right" if set(found) <= set(ticket["causes"]) else "wrong"), found


def main() -> None:
    """Print the counts for each part of the file, and every mistake."""
    parser = argparse.ArgumentParser(description="Measure how well free-text tickets are understood.")
    parser.add_argument("config", help="text search file, such as configs/llm/text-search.yaml")
    parser.add_argument("--tickets", default="tests/fixtures/free_text_tickets.jsonl")
    args = parser.parse_args()
    with open(args.tickets, encoding="utf-8") as handle:
        tickets = [json.loads(line) for line in handle if line.strip()]
    phrases, both = ReasoningEngine(), ReasoningEngine()
    both.text_search = load_text_search(args.config)
    for part in dict.fromkeys(ticket["part"] for ticket in tickets):
        rows = [ticket for ticket in tickets if ticket["part"] == part]
        print(f"\n{part}: {len(rows)} tickets, {sum(not t['causes'] for t in rows)} without a fault")
        for name, engine in (("phrases only", phrases), ("with meaning", both)):
            results = [judge(engine, ticket) for ticket in rows]
            counts = Counter(result for result, _ in results)
            print(f"  {name}: " + ", ".join(
                f"{counts[key]} {key}" for key in ("right", "wrong", "false alarm", "missed")
            ))
        for (result, found), ticket in zip(results, rows, strict=True):
            if result != "right":
                print(f"    {result}: {ticket['text']!r} {found} instead of {ticket['causes']}")


if __name__ == "__main__":
    main()

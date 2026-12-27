# Author: Rajib Dash
"""Measure how often the pipeline finds the known cause of labeled cases.

A case file has one JSON object per line, with the correct cause as
``label`` and records in the pipeline's usual input format::

    {"id": "case-1", "label": "M3", "records": [...]}

The label ``healthy`` marks a case without a fault. Any cause found there is
a false alarm.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ran_rca.api.pipeline import run_pipeline
from ran_rca.evaluation import metrics
from ran_rca.reasoning.causes import CHECK_TO_CAUSE
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.validation.validator import ScoringSettings

#: What a case counts as if the pipeline names no cause.
UNDECIDED = "M0"
#: Label of a case without a fault.
HEALTHY = "healthy"
_LABELS = {cause[0] for cause in CHECK_TO_CAUSE.values()} | {HEALTHY}


@dataclass
class LabeledCase:
    """One incident with its known root cause."""

    case_id: str
    label: str
    records: list[dict[str, Any]]


def load_cases(path: str) -> list[LabeledCase]:
    """Read a case file. Raises ``ValueError`` naming the first bad line,
    because skipping cases silently would distort the result."""
    cases = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                case = LabeledCase(str(data.get("id", number)), data["label"], data["records"])
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"line {number} is not a valid case: {exc!r}") from exc
            if case.label not in _LABELS:
                raise ValueError(f"line {number} has the unknown label {case.label!r}")
            if not isinstance(case.records, list):
                raise ValueError(f"line {number}: 'records' must be a list")
            cases.append(case)
    if not cases:
        raise ValueError("the file contains no cases")
    return cases


def evaluate(
    cases: list[LabeledCase],
    engine: ReasoningEngine | None = None,
    scoring: ScoringSettings | None = None,
) -> dict[str, Any]:
    """Diagnose every case and compare the top candidate with its label."""
    engine = engine or ReasoningEngine()
    labels = [case.label for case in cases]
    tops = [run_pipeline(c.records, c.case_id, engine, scoring).top_hypothesis for c in cases]
    predictions = [top.code if top else UNDECIDED for top in tops]
    # Naming no cause is the right answer for a healthy case.
    predictions = [
        HEALTHY if (label, code) == (HEALTHY, UNDECIDED) else code
        for label, code in zip(labels, predictions, strict=True)
    ]
    alarms = Counter(
        code for label, code in zip(labels, predictions, strict=True) if label == HEALTHY != code
    )
    return {
        "cases": len(cases),
        "accuracy": metrics.accuracy(labels, predictions),
        "macro_f1": metrics.macro_f1(labels, predictions),
        "undecided": predictions.count(UNDECIDED),
        "healthy_cases": labels.count(HEALTHY),
        "false_alarms": dict(sorted(alarms.items())),
        "verified": sum(bool(top and top.verified) for top in tops),
        "accuracy_by_cause": metrics.accuracy_by_cause(labels, predictions),
        "wrong": [
            {"id": case.case_id, "label": case.label, "predicted": prediction}
            for case, prediction in zip(cases, predictions, strict=True)
            if prediction != case.label
        ],
    }

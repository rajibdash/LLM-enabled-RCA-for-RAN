# Author: Rajib Dash
"""Build the inputs and targets of the paper's four training variants.

SEKA-FT combines a structured input with an explained answer. The other
variants leave out one or both, to show what each part contributes:

=============  =================  ==========================
Variant        Input              Answer to learn
=============  =================  ==========================
vanilla        raw table          cause only
structured     evidence blocks    cause only
explanation    raw table          checks, explanation, cause
seka           evidence blocks    checks, explanation, cause
=============  =================  ==========================
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from statistics import fmean

from ran_rca.common.models import EvidenceGroup
from ran_rca.correlation.correlator import correlate_by_entity, merge_groups
from ran_rca.evaluation.benchmark import LabeledCase
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.prompts.templates import build_context_block
from ran_rca.reasoning.checks import run_diagnostic_checks
from ran_rca.reasoning.decision_path import ORDERED_CHECKS
from ran_rca.reasoning.values import numeric_values
from ran_rca.training.examples import CASE_CANDIDATES, build_explanation, build_task

VARIANTS = ("vanilla", "structured", "explanation", "seka")
#: Values that describe the whole test, with how the paper summarizes them.
_OVERALL: dict[str, Callable[[list[float]], float]] = {
    "ue_speed_kmh": max,
    "ue_distance_km": max,
    "handover_count": max,
    "scheduled_rbs": fmean,
}
_DECISION = re.compile(r"final decision\W+([MR]\d+)", re.IGNORECASE)
_CHECK = re.compile(r"(\w+_check): (True|False)")


@dataclass
class Example:
    """One question with its answer."""

    question: str
    answer: str
    label: str
    #: The correct results of the paper's four ordered checks.
    checks: dict[str, bool]


def bottleneck(group: EvidenceGroup) -> EvidenceGroup:
    """Reduce a test to its slowest moment (the "Bottleneck Snapshot").

    Speed, distance, handovers and resource blocks describe the whole test, as
    in the paper. This also keeps the input short.
    """
    measured = [e for e in group.evidences if e.get("downlink_throughput_mbps") is not None]
    slowest = min(measured or group.evidences, key=lambda e: float(e.get("downlink_throughput_mbps") or 0))
    attributes = dict(slowest.attributes)
    for name, summarize in _OVERALL.items():
        if values := numeric_values(group, name):
            attributes[name] = round(summarize(values), 2)
    return replace(group, evidences=[replace(slowest, attributes=attributes)])


def raw_table(group: EvidenceGroup) -> str:
    """Return the measurements as a plain table, without any structure."""
    names = list(dict.fromkeys(name for e in group.evidences for name in e.attributes))
    rows = ["|".join(names)]
    for evidence in group.evidences:
        rows.append("|".join(str(evidence.attributes.get(name, "")) for name in names))
    return "\n".join(rows)


def build_example(case: LabeledCase, variant: str) -> Example:
    """Turn a labeled case into a question and the answer to learn."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    groups = correlate_by_entity(normalize_records(case.records))
    if not groups:
        raise ValueError(f"case {case.case_id} has no usable records")
    group = merge_groups([item for items in groups.values() for item in items])
    results = run_diagnostic_checks(group)
    checks = {name: results[name] for name in ORDERED_CHECKS}
    structured = variant in ("structured", "seka")
    context = build_context_block(bottleneck(group)) if structured else raw_table(group)
    question = build_task(CASE_CANDIDATES, context) + "\nEnd with: Final decision: <root cause number>"
    answer = f"Final decision: {case.label}"
    if variant in ("explanation", "seka"):
        answer = f"{build_explanation(checks, case.label, CASE_CANDIDATES)}\n{answer}"
    return Example(question, answer, case.label, checks)


def build_examples(cases: Iterable[LabeledCase], variant: str) -> list[Example]:
    """Turn labeled cases into questions with the answers to learn."""
    return [build_example(case, variant) for case in cases]


def read_answer(text: str) -> tuple[str, dict[str, bool]]:
    """Return the cause and the check results in a model's answer. The cause
    is ``M0`` if the answer names none."""
    decisions = _DECISION.findall(text)
    checks = {name: value == "True" for name, value in _CHECK.findall(text)}
    return (decisions[-1].upper() if decisions else "M0"), checks

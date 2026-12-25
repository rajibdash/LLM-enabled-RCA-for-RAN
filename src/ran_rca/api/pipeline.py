# Author: Rajib Dash
"""The end-to-end RCA pipeline as importable functions.

Wires together ingestion -> correlation -> reasoning -> validation into
the workflow described in Section 8 of docs/paper/AI-ML-or-LLM-RCA.md.

- ``run_incidents`` separates the records by entity and time first.
- ``run_pipeline`` treats all records as one incident.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
from typing import Any

from ran_rca.common.models import EvidenceGroup, RCAResult
from ran_rca.correlation.correlator import (
    DEFAULT_TIME_WINDOW,
    correlate_by_entity,
    merge_groups,
    split_incidents,
)
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.reasoning.checks import describe_symptom
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.validation.validator import ScoringSettings, verify_hypotheses


def _diagnose(
    group: EvidenceGroup,
    incident_id: str,
    engine: ReasoningEngine,
    scoring: ScoringSettings | None,
) -> RCAResult:
    """Diagnose one group of related evidence."""
    # Validate before ranking: validation lowers the scores that the
    # ranking depends on.
    hypotheses = engine.generate_hypotheses(group)
    hypotheses = verify_hypotheses(hypotheses, group, scoring)
    return RCAResult(
        incident_id=incident_id,
        ranked_hypotheses=engine.rank(hypotheses),
        symptom=describe_symptom(group, engine.thresholds),
        entities=sorted({str(e.entity_id) for e in group.evidences}),
        window_start=group.window_start,
        window_end=group.window_end,
    )


def run_pipeline(
    raw_records: list[dict[str, Any]],
    incident_id: str = "incident-unknown",
    engine: ReasoningEngine | None = None,
    scoring: ScoringSettings | None = None,
) -> RCAResult:
    """Diagnose all records together, as one incident.

    Use this when the records are known to belong together, for example a
    cell and the transport link behind it. Otherwise use ``run_incidents``.

    Args:
        raw_records: Records as described in the README's "Input Format".
        incident_id: Name shown in the report.
        engine: Custom engine, for example with other thresholds or
            ``ordered=True``. Defaults to a standard ``ReasoningEngine``.
        scoring: Custom penalties for validation.

    Returns:
        The ranked candidates. The list is empty if no record was usable.
    """
    groups_by_entity = correlate_by_entity(normalize_records(raw_records))
    all_groups = [group for groups in groups_by_entity.values() for group in groups]
    if not all_groups:
        return RCAResult(incident_id=incident_id)
    return _diagnose(merge_groups(all_groups), incident_id, engine or ReasoningEngine(), scoring)


def run_incidents(
    raw_records: list[dict[str, Any]],
    incident_id: str = "incident-unknown",
    engine: ReasoningEngine | None = None,
    scoring: ScoringSettings | None = None,
    time_window: timedelta = DEFAULT_TIME_WINDOW,
) -> list[RCAResult]:
    """Diagnose each entity and time window separately.

    Takes the same arguments as ``run_pipeline``, plus the longest gap
    allowed between records of one incident. If there are several results,
    each name gets the entity added, and a number if that entity has more
    than one incident. The list is empty if no record was usable.
    """
    engine = engine or ReasoningEngine()
    groups = split_incidents(normalize_records(raw_records), time_window)
    if len(groups) == 1:
        return [_diagnose(groups[0], incident_id, engine, scoring)]

    totals = Counter(group.entity_id for group in groups)
    numbers: Counter[str] = Counter()
    results = []
    for group in groups:
        name = f"{incident_id}/{group.entity_id}"
        if totals[group.entity_id] > 1:
            numbers[group.entity_id] += 1
            name += f"/{numbers[group.entity_id]}"
        results.append(_diagnose(group, name, engine, scoring))
    return results

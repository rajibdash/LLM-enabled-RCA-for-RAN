# Author: Rajib Dash
"""The end-to-end RCA pipeline as a single importable function.

Wires together ingestion -> correlation -> reasoning -> validation into
the workflow described in Section 8 of docs/paper/AI-ML-or-LLM-RCA.md.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ran_rca.common.models import RCAResult
from ran_rca.correlation.correlator import correlate_by_entity, merge_groups
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.validation.validator import verify_hypotheses


def run_pipeline(
    raw_records: List[Dict[str, Any]],
    incident_id: str = "incident-unknown",
    engine: ReasoningEngine | None = None,
) -> RCAResult:
    """Run the full evidence-grounded RCA pipeline over raw telemetry
    records for a single incident and return a ranked, verified result.
    """
    engine = engine or ReasoningEngine()

    evidences = normalize_records(raw_records)
    groups_by_entity = correlate_by_entity(evidences)

    all_groups = [group for groups in groups_by_entity.values() for group in groups]
    if not all_groups:
        return RCAResult(incident_id=incident_id, ranked_hypotheses=[])

    merged_group = merge_groups(all_groups)

    hypotheses = engine.generate_hypotheses(merged_group)
    hypotheses = verify_hypotheses(hypotheses, merged_group)
    ranked = engine.rank(hypotheses)

    return RCAResult(incident_id=incident_id, ranked_hypotheses=ranked)

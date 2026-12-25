# Author: Rajib Dash
"""Diagnostic checks: turn an evidence group into true/false answers.

Follows the diagnostic-check style of SEKA-FT's decision-path control
(Section 4.2 of docs/paper/AI-ML-or-LLM-RCA.md). Unlike the paper, which
runs its checks in order, every check here is evaluated each time.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List

from ran_rca.common.models import EvidenceGroup, EvidenceLayer

logger = logging.getLogger(__name__)


@dataclass
class DiagnosticThresholds:
    """Thresholds for the deterministic diagnostic checks, mirroring the
    paper's example definitions (e.g. "vehicle speed exceeds 40 km/h",
    "average scheduled RBs below 160")."""

    high_speed_kmh: float = 40.0
    low_rb_count: float = 160.0
    frequent_handover_count: int = 3
    overshoot_distance_km: float = 1.0
    aggressive_downtilt_deg: float = 20.0


def _numeric_values(group: EvidenceGroup, key: str) -> List[float]:
    """Collect the usable numeric values of one attribute across a group.

    Numbers stored as text (e.g. ``"90"``) are converted. Values that are
    not finite numbers are skipped with a warning, so one bad reading does
    not stop the diagnosis.
    """
    values: List[float] = []
    for evidence in group.evidences:
        raw = evidence.get(key)
        if raw is None:
            continue
        try:
            if isinstance(raw, bool):
                raise TypeError("boolean is not a measurement")
            number = float(raw)
            if not math.isfinite(number):
                raise ValueError("value is not finite")
        except (TypeError, ValueError, OverflowError) as exc:
            logger.warning(
                "Ignoring non-numeric %s=%r for entity %s (%s)",
                key, raw, evidence.entity_id, exc,
            )
            continue
        values.append(number)
    return values


def run_diagnostic_checks(
    group: EvidenceGroup, thresholds: DiagnosticThresholds | None = None
) -> Dict[str, bool]:
    """Reduce an evidence group to a compact set of interpretable
    diagnostic checks (Step 1 of SEKA-FT's two-step explanation design)."""
    thresholds = thresholds or DiagnosticThresholds()
    checks: Dict[str, bool] = {}

    speeds = _numeric_values(group, "ue_speed_kmh")
    checks["speed_check"] = bool(speeds) and max(speeds) > thresholds.high_speed_kmh

    rbs = _numeric_values(group, "scheduled_rbs")
    checks["low_rb_check"] = bool(rbs) and (sum(rbs) / len(rbs)) < thresholds.low_rb_count

    handover_counts = _numeric_values(group, "handover_count")
    checks["handover_check"] = (
        bool(handover_counts) and max(handover_counts) >= thresholds.frequent_handover_count
    )

    distances = _numeric_values(group, "ue_distance_km")
    checks["distance_check"] = bool(distances) and max(distances) > thresholds.overshoot_distance_km

    downtilts = _numeric_values(group, "mechanical_downtilt_deg")
    checks["downtilt_check"] = bool(downtilts) and max(downtilts) > thresholds.aggressive_downtilt_deg

    pci_collisions = [e for e in group.evidences if e.get("pci_mod_collision") is True]
    checks["interference_check"] = bool(pci_collisions)

    cross_layer = len({e.layer for e in group.evidences}) > 1
    checks["transport_check"] = cross_layer and any(
        e.layer == EvidenceLayer.TRANSPORT for e in group.evidences
    )

    return checks

# Author: Rajib Dash
"""Diagnostic checks: turn an evidence group into true/false answers.

Follows the diagnostic-check style of SEKA-FT's decision-path control
(Section 4.2 of docs/paper/AI-ML-or-LLM-RCA.md). Every check is evaluated
here; ``decision_path`` applies the paper's ordering on top of the results.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from ran_rca.common.models import Evidence, EvidenceGroup, EvidenceLayer

logger = logging.getLogger(__name__)

#: Cells whose physical cell identities are equal modulo this value can
#: interfere with each other (cause M5 in the paper).
PCI_MODULUS = 30

#: Typical height of a phone above the ground, used with the antenna height.
UE_HEIGHT_M = 1.5


@dataclass
class DiagnosticThresholds:
    """Limits used by the diagnostic checks.

    The throughput, speed, resource-block and distance values come from the
    paper. It gives no numbers for handovers or downtilt, so those two are
    this project's own choices and should be tuned for each network.
    """

    low_throughput_mbps: float = 600.0
    high_speed_kmh: float = 40.0
    low_rb_count: float = 160.0
    frequent_handover_count: int = 3
    overshoot_distance_km: float = 1.0
    #: Compared with mechanical plus digital tilt.
    aggressive_downtilt_deg: float = 20.0
    # Limits for the checks this project adds. They are common rules of thumb,
    # not values from the paper.
    low_sinr_db: float = 0.0
    high_bler_pct: float = 20.0
    low_mimo_rank: float = 1.5
    high_vswr: float = 1.5
    frequent_rlf_count: int = 3


def _numeric_values(group: EvidenceGroup, key: str) -> list[float]:
    """Collect the usable numeric values of one attribute across a group.

    Numbers stored as text (e.g. ``"90"``) are converted. Values that are
    not finite numbers are skipped with a warning, so one bad reading does
    not stop the diagnosis.
    """
    values: list[float] = []
    for evidence in group.evidences:
        raw = evidence.get(key)
        if raw is None:
            continue
        try:
            # float(True) is 1.0, so booleans must be refused explicitly.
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


def _as_pci(value: Any) -> int | None:
    """Return ``value`` as a physical cell identity, or ``None``."""
    try:
        if isinstance(value, bool):
            return None
        number = float(value)
        return int(number) if number >= 0 and number == int(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _has_pci_collision(group: EvidenceGroup) -> bool:
    """True if a collision is reported, or if the serving cell and a
    neighbor in the same record have the same PCI modulo 30."""
    for evidence in group.evidences:
        if evidence.get("pci_mod_collision") is True:
            return True
        serving = _as_pci(evidence.get("serving_pci"))
        neighbors = evidence.get("neighbor_pcis")
        if serving is None or neighbors is None:
            continue
        if not isinstance(neighbors, (list, tuple)):
            neighbors = [neighbors]
        for neighbor in map(_as_pci, neighbors):
            if neighbor is not None and neighbor % PCI_MODULUS == serving % PCI_MODULUS:
                return True
    return False


def _has_faster_neighbor(group: EvidenceGroup) -> bool:
    """True if a record shows a neighbor cell offering higher throughput
    than the serving cell (cause M7 in the paper)."""
    # Compare within one record only: values measured at different times or
    # places say nothing about which cell was better at that moment.
    for evidence in group.evidences:
        single = EvidenceGroup(entity_id=evidence.entity_id, evidences=[evidence])
        serving = _numeric_values(single, "downlink_throughput_mbps")
        neighbor = _numeric_values(single, "neighbor_throughput_mbps")
        if serving and neighbor and neighbor[0] > serving[0]:
            return True
    return False


def _has_aggressive_downtilt(group: EvidenceGroup, limit: float) -> bool:
    """True if an antenna points down by more than ``limit`` degrees and that
    can explain a weak signal for the user (cause M3 in the paper).

    The antenna points down by its mechanical tilt plus its digital
    (electrical) tilt. They can be recorded separately, so the values are
    collected per entity.
    """
    by_entity: dict[str, list[Evidence]] = {}
    for evidence in group.evidences:
        by_entity.setdefault(evidence.entity_id, []).append(evidence)
    for entity_id, evidences in by_entity.items():
        single = EvidenceGroup(entity_id=entity_id, evidences=evidences)
        # Exports may use a number such as 255 for "default". That is not an
        # angle, so it must not be added.
        tilt = sum(
            max((v for v in _numeric_values(single, key) if abs(v) <= 90), default=0.0)
            for key in ("mechanical_downtilt_deg", "digital_tilt_deg")
        )
        if tilt > limit and _beam_misses_user(single, tilt):
            return True
    return False


def _beam_misses_user(group: EvidenceGroup, tilt: float) -> bool:
    """True unless geometry shows that every measured position lies within or
    below the antenna's main beam, where too much tilt cannot be the cause.

    Seen from the antenna, a user at ground distance d is atan(height / d)
    below the horizon. Too much tilt weakens the signal of users above the
    beam. If the beam width is unknown, the beam's center is used.
    """
    heights = [h for h in _numeric_values(group, "antenna_height_m") if h > UE_HEIGHT_M]
    distances = [d for d in _numeric_values(group, "ue_distance_km") if d >= 0]
    if not heights or not distances:
        return True  # Not enough data to rule tilt out.
    widths = [w for w in _numeric_values(group, "vertical_beamwidth_deg") if 0 < w <= 90]
    upper_edge = tilt - max(widths, default=0.0) / 2
    # The farthest position is the one most likely to be above the beam.
    angle = math.degrees(math.atan2(max(heights) - UE_HEIGHT_M, max(distances) * 1000))
    return angle < upper_edge


def describe_symptom(
    group: EvidenceGroup, thresholds: DiagnosticThresholds | None = None
) -> str:
    """Describe the throughput symptom the diagnosis tries to explain, or
    return an empty string if no throughput was measured."""
    target = (thresholds or DiagnosticThresholds()).low_throughput_mbps
    values = _numeric_values(group, "downlink_throughput_mbps")
    if not values:
        return ""
    lowest = min(values)
    relation = "below" if lowest < target else "not below"
    return f"Lowest downlink throughput {lowest:g} Mbps, {relation} the {target:g} Mbps threshold"


def _added_checks(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> dict[str, bool]:
    """Run the checks this project adds to the paper's causes.

    A check without data is left out, so that "False" always means that the
    value was measured and is fine.
    """
    checks: dict[str, bool] = {}
    # These values vary from moment to moment, so the average counts.
    if sinr := _numeric_values(group, "serving_ss_sinr_db"):
        checks["sinr_check"] = sum(sinr) / len(sinr) < thresholds.low_sinr_db
    if bler := [v for v in _numeric_values(group, "dl_bler_pct") if 0 <= v <= 100]:
        checks["bler_check"] = sum(bler) / len(bler) > thresholds.high_bler_pct
    if rank := [v for v in _numeric_values(group, "mimo_rank") if v >= 1]:
        checks["rank_check"] = sum(rank) / len(rank) < thresholds.low_mimo_rank
    # One bad value is enough here. A VSWR below 1 is physically impossible.
    if vswr := [v for v in _numeric_values(group, "vswr") if v >= 1]:
        checks["vswr_check"] = max(vswr) > thresholds.high_vswr
    if failures := _numeric_values(group, "rlf_count"):
        checks["rlf_check"] = max(failures) >= thresholds.frequent_rlf_count
    return checks


def run_diagnostic_checks(
    group: EvidenceGroup, thresholds: DiagnosticThresholds | None = None
) -> dict[str, bool]:
    """Reduce an evidence group to a compact set of interpretable
    diagnostic checks (Step 1 of SEKA-FT's two-step explanation design)."""
    thresholds = thresholds or DiagnosticThresholds()
    checks: dict[str, bool] = {}

    # Most checks use the worst value seen, because one bad moment is enough
    # to cause a problem. Missing data never makes a check positive.

    speeds = _numeric_values(group, "ue_speed_kmh")
    checks["speed_check"] = bool(speeds) and max(speeds) > thresholds.high_speed_kmh

    # The paper defines this check on the average, not the lowest value.
    rbs = _numeric_values(group, "scheduled_rbs")
    checks["low_rb_check"] = bool(rbs) and (sum(rbs) / len(rbs)) < thresholds.low_rb_count

    handover_counts = _numeric_values(group, "handover_count")
    checks["handover_check"] = (
        bool(handover_counts) and max(handover_counts) >= thresholds.frequent_handover_count
    )

    distances = _numeric_values(group, "ue_distance_km")
    checks["distance_check"] = bool(distances) and max(distances) > thresholds.overshoot_distance_km

    checks["downtilt_check"] = _has_aggressive_downtilt(group, thresholds.aggressive_downtilt_deg)

    checks["interference_check"] = _has_pci_collision(group)
    checks["neighbor_check"] = _has_faster_neighbor(group)

    # This shows that transport evidence exists next to other evidence, not
    # that the transport network is faulty.
    layers = group.covered_layers()
    checks["transport_check"] = len(layers) > 1 and EvidenceLayer.TRANSPORT in layers

    checks.update(_added_checks(group, thresholds))
    return checks

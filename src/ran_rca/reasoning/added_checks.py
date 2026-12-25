# Author: Rajib Dash
"""Checks this project adds to the paper's causes (R1 to R19).

Each one reads a common counter, alarm state or planning value. A check
without data is left out of the result, so that "False" always means that the
value was measured and is fine. The limits are rules of thumb.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from statistics import mean
from typing import TYPE_CHECKING, Any, NamedTuple

from ran_rca.common.models import Evidence, EvidenceGroup
from ran_rca.reasoning.values import numeric_values, truth_values

if TYPE_CHECKING:
    from ran_rca.reasoning.checks import DiagnosticThresholds

_PERCENT = (0.0, 100.0)

#: Records name the planned value of a setting with this prefix, for example
#: ``planned_mechanical_downtilt_deg``.
PLANNED_PREFIX = "planned_"


class _Limit(NamedTuple):
    """One measured value compared with one limit."""

    check: str
    attribute: str
    combine: Callable[[list[float]], float]
    bad_if: str
    threshold: str
    valid: tuple[float, float] = (-math.inf, math.inf)


# Values that vary from moment to moment are averaged. For the others, one bad
# value is enough. Values outside the valid range are placeholders or errors.
_LIMITS = (
    _Limit("sinr_check", "serving_ss_sinr_db", mean, "below", "low_sinr_db"),
    _Limit("bler_check", "dl_bler_pct", mean, "above", "high_bler_pct", _PERCENT),
    _Limit("rank_check", "mimo_rank", mean, "below", "low_mimo_rank", (1, 64)),
    _Limit("vswr_check", "vswr", max, "above", "high_vswr", (1, math.inf)),
    _Limit("rlf_check", "rlf_count", max, "at least", "frequent_rlf_count"),
    # 3GPP reports RSRP between -156 and -31 dBm.
    _Limit("coverage_check", "serving_ss_rsrp_dbm", mean, "below", "weak_rsrp_dbm", (-156, -31)),
    _Limit("load_check", "prb_utilization_pct", mean, "above", "high_prb_utilization_pct", _PERCENT),
    _Limit("pdcch_check", "pdcch_utilization_pct", mean, "above", "high_pdcch_utilization_pct", _PERCENT),
    _Limit("uplink_noise_check", "ul_interference_dbm", mean, "above", "high_ul_interference_dbm", (-140, 0)),
    _Limit(
        "handover_failure_check", "handover_failure_pct", mean, "above", "high_handover_failure_pct", _PERCENT
    ),
    _Limit("neighbor_list_check", "missing_neighbor_count", max, "at least", "missing_neighbor_limit"),
)


def run_added_checks(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> dict[str, bool]:
    """Run every added check that has data."""
    checks: dict[str, bool] = {}
    for item in _LIMITS:
        low, high = item.valid
        if values := [v for v in numeric_values(group, item.attribute) if low <= v <= high]:
            value, limit = item.combine(values), getattr(thresholds, item.threshold)
            checks[item.check] = {
                "below": value < limit,
                "above": value > limit,
                "at least": value >= limit,
            }[item.bad_if]
    for check, attribute in (("sync_check", "sync_lost"), ("energy_saving_check", "energy_saving_active")):
        if states := truth_values(group, attribute):
            checks[check] = any(states)

    results = {
        "link_adaptation_check": _slow_despite_good_signal(group, thresholds),
        "carrier_check": _carriers_missing(group),
        "branch_check": _branches_differ(group, thresholds.branch_imbalance_db),
        "traffic_check": _traffic_collapsed(group, thresholds.low_traffic_pct),
        "backhaul_check": _backhaul_congested(group, thresholds),
    }
    checks.update({name: result for name, result in results.items() if result is not None})
    if (differences := find_plan_differences(group)) is not None:
        checks["plan_check"] = bool(differences)
    return checks


def _slow_despite_good_signal(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Low modulation is normal with a poor signal, but not with a good one."""
    sinr = numeric_values(group, "serving_ss_sinr_db")
    mcs = [v for v in numeric_values(group, "dl_mcs") if 0 <= v <= 31]
    if not sinr or not mcs:
        return None
    return mean(sinr) >= thresholds.good_sinr_db and mean(mcs) < thresholds.low_mcs


def _carriers_missing(group: EvidenceGroup) -> bool | None:
    """Compare the carriers in use with the number that should be."""
    active = numeric_values(group, "active_carriers")
    expected = numeric_values(group, "expected_carriers")
    return mean(active) < min(expected) if active and expected else None


def _branches_differ(group: EvidenceGroup, limit: float) -> bool | None:
    """The branches of one antenna should receive about equally well."""
    spreads = []
    for evidence in group.evidences:
        levels = evidence.get("branch_rssi_dbm")
        if isinstance(levels, (list, tuple)):
            numbers = numeric_values(_group([_with(evidence, "level", v) for v in levels]), "level")
            if len(numbers) > 1:
                spreads.append(max(numbers) - min(numbers))
    return max(spreads) > limit if spreads else None


def _traffic_collapsed(group: EvidenceGroup, limit_pct: float) -> bool | None:
    """A sleeping cell raises no alarm, but its traffic almost stops."""
    traffic = [v for v in numeric_values(group, "cell_traffic_gb") if v >= 0]
    usual = [v for v in numeric_values(group, "usual_cell_traffic_gb") if v > 0]
    return mean(traffic) < mean(usual) * limit_pct / 100 if traffic and usual else None


def _backhaul_congested(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Lost packets or a full link both show congestion."""
    loss = [v for v in numeric_values(group, "backhaul_packet_loss_pct") if 0 <= v <= 100]
    usage = [v for v in numeric_values(group, "backhaul_utilization_pct") if 0 <= v <= 100]
    if not loss and not usage:
        return None
    return bool(
        (loss and mean(loss) > thresholds.high_backhaul_loss_pct)
        or (usage and mean(usage) > thresholds.high_backhaul_utilization_pct)
    )


def find_plan_differences(group: EvidenceGroup) -> list[str] | None:
    """Describe the settings that differ from their planned value.

    The latest value of each counts. Returns ``None`` if no setting has both
    a planned and an actual value.
    """
    latest: dict[str, dict[str, Any]] = {}
    for evidence in sorted(group.evidences, key=lambda e: e.timestamp):
        known = {k: v for k, v in evidence.attributes.items() if v is not None}
        latest.setdefault(evidence.entity_id, {}).update(known)
    compared, differences = False, []
    for values in latest.values():
        for name, planned in values.items():
            setting = name.removeprefix(PLANNED_PREFIX)
            if setting == name or setting not in values:
                continue
            compared = True
            if not _same(values[setting], planned):
                differences.append(f"{setting} is {values[setting]}, planned {planned}")
    return differences if compared else None


def _same(first: Any, second: Any) -> bool:
    """Compare two settings; 4, 4.0 and "4" are equal, and case is ignored."""
    try:
        return math.isclose(float(first), float(second), abs_tol=1e-6)
    except (TypeError, ValueError, OverflowError):
        return str(first).strip().casefold() == str(second).strip().casefold()


def _group(evidences: list[Evidence]) -> EvidenceGroup:
    """Wrap evidence in a group, for the functions that expect one."""
    return EvidenceGroup(entity_id="", evidences=evidences)


def _with(evidence: Evidence, name: str, value: Any) -> Evidence:
    """Copy where and when of an evidence item, with a single attribute."""
    return Evidence(
        evidence.source, evidence.evidence_type, evidence.entity_id, evidence.timestamp, {name: value}
    )

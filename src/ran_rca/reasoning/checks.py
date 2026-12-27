# Author: Rajib Dash
"""Diagnostic checks: turn an evidence group into true/false answers.

Follows the diagnostic-check style of SEKA-FT's decision-path control
(Section 4.2 of docs/paper/AI-ML-or-LLM-RCA.md). Every check is evaluated
here; ``decision_path`` applies the paper's ordering on top of the results.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ran_rca.common.models import Evidence, EvidenceGroup, EvidenceLayer
from ran_rca.reasoning.added_checks import run_added_checks
from ran_rca.reasoning.values import numeric_values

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
    #: Limit for narrow carriers, as a share of ``carrier_rbs``. 160 of the 273
    #: resource blocks of a 100 MHz carrier are 59%.
    low_rb_share_pct: float = 59.0
    frequent_handover_count: int = 3
    overshoot_distance_km: float = 1.0
    #: Compared with mechanical plus digital tilt.
    aggressive_downtilt_deg: float = 20.0
    # Limits for the checks this project adds. They are common rules of thumb,
    # not values from the paper.
    low_sinr_db: float = 0.0
    high_bler_pct: float = 20.0
    #: The block error rate is ignored if fewer resource blocks are in use.
    min_prb_for_bler_pct: float = 1.0
    low_mimo_rank: float = 1.5
    high_vswr: float = 1.5
    frequent_rlf_count: int = 3
    weak_rsrp_dbm: float = -110.0
    high_prb_utilization_pct: float = 90.0
    #: With fewer active users, a full cell is not overloaded.
    min_users_for_overload: float = 2.0
    #: This many active users or more, if the usual number is unknown.
    many_active_users: float = 20.0
    #: Speed for each user below this, if the usual speed is unknown.
    slow_user_mbps: float = 5.0
    #: More active users than usual, by at least this much.
    more_users_pct: float = 50.0
    #: Slower than usual, by more than this.
    slower_user_pct: float = 30.0
    #: With less load than this, users are not slow because of the crowd.
    min_prb_for_crowd_pct: float = 40.0
    high_pdcch_utilization_pct: float = 90.0
    high_ul_interference_dbm: float = -105.0
    high_handover_failure_pct: float = 5.0
    missing_neighbor_limit: int = 1
    #: Low modulation counts as a fault only if the SINR is at least this good.
    good_sinr_db: float = 15.0
    low_mcs: float = 10.0
    branch_imbalance_db: float = 6.0
    #: Traffic below this share of the usual amount.
    low_traffic_pct: float = 10.0
    high_backhaul_loss_pct: float = 1.0
    high_backhaul_utilization_pct: float = 90.0
    #: Total tilt below this.
    low_total_downtilt_deg: float = 2.0
    #: Average angle between user and antenna direction above this.
    wrong_direction_deg: float = 90.0
    #: Downlink SINR minus uplink SINR above this.
    uplink_gap_db: float = 15.0
    #: This many or more.
    frequent_beam_failure_count: int = 3
    #: A neighbor this close to the serving cell counts as equally strong.
    overlap_margin_db: float = 6.0
    #: This many equally strong neighbors or more.
    overlapping_neighbor_limit: int = 3
    #: Average above this.
    high_pucch_utilization_pct: float = 90.0
    #: Average above this.
    high_prach_failure_pct: float = 10.0
    #: Speed at this share of a limit counts as reaching it.
    near_limit_pct: float = 95.0
    #: Average above this.
    high_baseband_load_pct: float = 90.0
    #: Average above this.
    high_license_usage_pct: float = 95.0
    #: Average above this.
    high_cqi_age_ms: float = 160.0
    #: Average below this, with a SINR of at least good_sinr_db.
    low_cqi: float = 7.0
    #: Average above this.
    high_rlc_retransmission_pct: float = 2.0
    #: 5G share below this, with a SINR of at least good_sinr_db.
    low_nr_share_pct: float = 50.0
    #: Load difference to a neighbor above this.
    load_gap_pct: float = 40.0
    #: Any value above this.
    high_temperature_c: float = 85.0
    #: For 48 V systems.
    low_supply_voltage_v: float = 43.0
    #: Throughput lost since the upgrade above this.
    upgrade_loss_pct: float = 20.0
    #: This many or more.
    frequent_son_change_count: int = 5
    #: Average above this.
    high_backhaul_delay_ms: float = 20.0
    #: Average above this.
    high_backhaul_jitter_ms: float = 5.0
    #: This many or more.
    fronthaul_error_limit: int = 10
    #: Average above this.
    high_fronthaul_utilization_pct: float = 90.0
    #: Receive level below normal by more than this.
    microwave_fade_db: float = 10.0
    #: Average above this.
    high_core_load_pct: float = 90.0
    #: Average above this.
    high_server_delay_ms: float = 200.0
    #: Average above this.
    high_tcp_retransmission_pct: float = 2.0
    #: A weak signal this close to the site suggests a blocked path.
    close_distance_km: float = 0.3
    #: From this signal strength, a low SINR points to interference.
    strong_rsrp_dbm: float = -95.0
    #: Average neighbor load above this.
    busy_neighbor_pct: float = 70.0
    #: Records needed to compare interference with load.
    min_interference_samples: int = 6
    #: Interference follows the load from this correlation.
    follows_load_correlation: float = 0.7
    #: Interference is independent of the load below this correlation.
    ignores_load_correlation: float = 0.3
    #: First uplink symbols stronger than the last by more than this.
    symbol_slope_db: float = 6.0
    # Limits for the 4G anchor cell of non-standalone 5G.
    #: Average 4G signal strength below this.
    weak_anchor_rsrp_dbm: float = -110.0
    #: Average 4G SINR below this.
    low_anchor_sinr_db: float = 0.0
    #: Average load of the 4G cell above this.
    high_anchor_load_pct: float = 90.0
    #: Average share of failed attempts to add 5G above this.
    high_nr_addition_failure_pct: float = 5.0
    #: Unexpected losses of the 5G part, this many or more.
    frequent_nr_leg_failure_count: int = 3
    #: This many or more.
    frequent_anchor_handover_count: int = 3
    #: This many or more.
    frequent_anchor_rlf_count: int = 3
    #: Long incidents are also examined in parts of this length; 0 turns it off.
    short_fault_minutes: float = 60.0
    #: Records compared on each side of a sudden change.
    change_samples: int = 5
    #: Smallest sudden change of signal strength, SINR or interference.
    sudden_change_db: float = 6.0
    #: Smallest sudden change of the block error rate.
    sudden_change_pct: float = 20.0
    #: A change must be this many times larger than the usual scatter.
    change_noise_factor: float = 3.0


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
        serving = numeric_values(single, "downlink_throughput_mbps")
        neighbor = numeric_values(single, "neighbor_throughput_mbps")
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
            max((v for v in numeric_values(single, key) if abs(v) <= 90), default=0.0)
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
    heights = [h for h in numeric_values(group, "antenna_height_m") if h > UE_HEIGHT_M]
    distances = [d for d in numeric_values(group, "ue_distance_km") if d >= 0]
    if not heights or not distances:
        return True  # Not enough data to rule tilt out.
    widths = [w for w in numeric_values(group, "vertical_beamwidth_deg") if 0 < w <= 90]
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
    values = numeric_values(group, "downlink_throughput_mbps")
    if not values:
        return ""
    lowest = min(values)
    relation = "below" if lowest < target else "not below"
    return f"Lowest downlink throughput {lowest:g} Mbps, {relation} the {target:g} Mbps threshold"


def checks_without_data(group: EvidenceGroup) -> list[str]:
    """Name the checks M1 to M8 whose data is missing.

    ``run_diagnostic_checks`` reports them as ``False``, as in the paper. That
    must not be read as "measured and fine". The added checks need no such
    list, because they are left out if they have no data.
    """
    evidences = group.evidences

    def together(*names: str) -> bool:
        """True if one record has all of these fields."""
        return any(all(e.get(name) is not None for name in names) for e in evidences)

    measured = {
        "speed_check": together("ue_speed_kmh"),
        "low_rb_check": together("scheduled_rbs"),
        "handover_check": together("handover_count"),
        "distance_check": together("ue_distance_km"),
        "downtilt_check": together("mechanical_downtilt_deg") or together("digital_tilt_deg"),
        "interference_check": together("pci_mod_collision") or together("serving_pci", "neighbor_pcis"),
        "neighbor_check": together("downlink_throughput_mbps", "neighbor_throughput_mbps"),
        "transport_check": EvidenceLayer.TRANSPORT in group.covered_layers(),
    }
    return [name for name, found in measured.items() if not found]


def _low_rb_limit(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> float:
    """Return the paper's limit, or less for a carrier that is too narrow to
    reach it, if its size is known."""
    sizes = [size for size in numeric_values(group, "carrier_rbs") if size > 0]
    if not sizes:
        return thresholds.low_rb_count
    return min(thresholds.low_rb_count, max(sizes) * thresholds.low_rb_share_pct / 100)


def run_diagnostic_checks(
    group: EvidenceGroup, thresholds: DiagnosticThresholds | None = None
) -> dict[str, bool]:
    """Reduce an evidence group to a compact set of interpretable
    diagnostic checks (Step 1 of SEKA-FT's two-step explanation design)."""
    thresholds = thresholds or DiagnosticThresholds()
    checks: dict[str, bool] = {}

    # Most checks use the worst value seen, because one bad moment is enough
    # to cause a problem. Missing data never makes a check positive.

    speeds = numeric_values(group, "ue_speed_kmh")
    checks["speed_check"] = bool(speeds) and max(speeds) > thresholds.high_speed_kmh

    # The paper defines this check on the average, not the lowest value.
    rbs = numeric_values(group, "scheduled_rbs")
    checks["low_rb_check"] = bool(rbs) and (sum(rbs) / len(rbs)) < _low_rb_limit(group, thresholds)

    handover_counts = numeric_values(group, "handover_count")
    checks["handover_check"] = (
        bool(handover_counts) and max(handover_counts) >= thresholds.frequent_handover_count
    )

    distances = numeric_values(group, "ue_distance_km")
    checks["distance_check"] = bool(distances) and max(distances) > thresholds.overshoot_distance_km

    checks["downtilt_check"] = _has_aggressive_downtilt(group, thresholds.aggressive_downtilt_deg)

    checks["interference_check"] = _has_pci_collision(group)
    checks["neighbor_check"] = _has_faster_neighbor(group)

    # This shows that transport evidence exists next to other evidence, not
    # that the transport network is faulty.
    layers = group.covered_layers()
    checks["transport_check"] = len(layers) > 1 and EvidenceLayer.TRANSPORT in layers

    checks.update(run_added_checks(group, thresholds))
    return checks

# Author: Rajib Dash
"""Checks this project adds to the paper's causes (R1 to R57).

Each one reads a common counter, alarm state or planning value. A check
without data is left out of the result, so that "False" always means that the
value was measured and is fine. The limits are rules of thumb.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import replace
from statistics import correlation, mean
from typing import TYPE_CHECKING, Any, NamedTuple

from ran_rca.common.models import Evidence, EvidenceGroup
from ran_rca.reasoning.alarms import find_alarms
from ran_rca.reasoning.values import numeric_values, truth_values

if TYPE_CHECKING:
    from ran_rca.reasoning.checks import DiagnosticThresholds

logger = logging.getLogger(__name__)

_PERCENT = (0.0, 100.0)
_POSITIVE = (0.0, math.inf)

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
    _Limit("rank_check", "mimo_rank", mean, "below", "low_mimo_rank", (1, 64)),
    _Limit("vswr_check", "vswr", max, "above", "high_vswr", (1, math.inf)),
    _Limit("rlf_check", "rlf_count", max, "at least", "frequent_rlf_count"),
    # 3GPP reports RSRP between -156 and -31 dBm.
    _Limit("coverage_check", "serving_ss_rsrp_dbm", mean, "below", "weak_rsrp_dbm", (-156, -31)),
    _Limit("pdcch_check", "pdcch_utilization_pct", mean, "above", "high_pdcch_utilization_pct", _PERCENT),
    _Limit("uplink_noise_check", "ul_interference_dbm", mean, "above", "high_ul_interference_dbm", (-140, 0)),
    _Limit(
        "handover_failure_check", "handover_failure_pct", mean, "above", "high_handover_failure_pct", _PERCENT
    ),
    _Limit("neighbor_list_check", "missing_neighbor_count", max, "at least", "missing_neighbor_limit"),
    # Several lines for one check mean that any of them is enough.
    _Limit("backhaul_check", "backhaul_packet_loss_pct", mean, "above", "high_backhaul_loss_pct", _PERCENT),
    _Limit(
        "backhaul_check", "backhaul_utilization_pct", mean, "above", "high_backhaul_utilization_pct", _PERCENT
    ),
    _Limit("beam_check", "beam_failure_count", max, "at least", "frequent_beam_failure_count"),
    _Limit(
        "uplink_control_check", "pucch_utilization_pct", mean, "above", "high_pucch_utilization_pct", _PERCENT
    ),
    _Limit("uplink_control_check", "prach_failure_pct", mean, "above", "high_prach_failure_pct", _PERCENT),
    _Limit("baseband_check", "baseband_load_pct", mean, "above", "high_baseband_load_pct", _PERCENT),
    _Limit("baseband_check", "license_usage_pct", mean, "above", "high_license_usage_pct", _POSITIVE),
    _Limit("cqi_check", "cqi_age_ms", mean, "above", "high_cqi_age_ms", _POSITIVE),
    _Limit("rlc_check", "rlc_retransmission_pct", mean, "above", "high_rlc_retransmission_pct", _PERCENT),
    _Limit("temperature_check", "unit_temperature_c", max, "above", "high_temperature_c", (-60, 200)),
    _Limit("son_check", "son_change_count", max, "at least", "frequent_son_change_count"),
    _Limit("backhaul_delay_check", "backhaul_delay_ms", mean, "above", "high_backhaul_delay_ms", _POSITIVE),
    _Limit("backhaul_delay_check", "backhaul_jitter_ms", mean, "above", "high_backhaul_jitter_ms", _POSITIVE),
    _Limit("fronthaul_check", "fronthaul_error_count", max, "at least", "fronthaul_error_limit"),
    _Limit(
        "fronthaul_check",
        "fronthaul_utilization_pct",
        mean,
        "above",
        "high_fronthaul_utilization_pct",
        _PERCENT,
    ),
    _Limit("core_check", "core_load_pct", mean, "above", "high_core_load_pct", _PERCENT),
    _Limit("server_check", "server_delay_ms", mean, "above", "high_server_delay_ms", _POSITIVE),
    _Limit("server_check", "tcp_retransmission_pct", mean, "above", "high_tcp_retransmission_pct", _PERCENT),
)


# In non-standalone 5G, a 4G cell (the anchor) controls the connection. These
# values describe that 4G cell and the 5G part it adds. The valid range of the
# 4G signal strength is the one 3GPP defines for LTE.
_ANCHOR_LIMITS = (
    _Limit("anchor_signal_check", "anchor_rsrp_dbm", mean, "below", "weak_anchor_rsrp_dbm", (-156, -44)),
    _Limit("anchor_signal_check", "anchor_sinr_db", mean, "below", "low_anchor_sinr_db"),
    _Limit(
        "anchor_load_check", "anchor_prb_utilization_pct", mean, "above", "high_anchor_load_pct", _PERCENT
    ),
    _Limit(
        "nr_addition_check",
        "nr_addition_failure_pct",
        mean,
        "above",
        "high_nr_addition_failure_pct",
        _PERCENT,
    ),
    _Limit("nr_addition_check", "nr_leg_failure_count", max, "at least", "frequent_nr_leg_failure_count"),
    _Limit(
        "anchor_change_check", "anchor_handover_count", max, "at least", "frequent_anchor_handover_count"
    ),
    _Limit("anchor_change_check", "anchor_rlf_count", max, "at least", "frequent_anchor_rlf_count"),
)

#: Spellings of the two ways to run 5G, without spaces, hyphens and case.
_STANDALONE = frozenset({"sa", "standalone"})
_NON_STANDALONE = frozenset({"nsa", "nonstandalone", "endc"})


#: Alarm states and other yes/no reports from the equipment.
_FLAGS = (
    ("sync_check", "sync_lost"),
    ("energy_saving_check", "energy_saving_active"),
    ("hardware_check", "hardware_alarm"),
    ("power_check", "on_battery"),
    ("software_check", "software_crashed"),
    ("phone_check", "ue_throttled"),
)


def run_added_checks(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> dict[str, bool]:
    """Run every added check that has data."""
    found: list[tuple[str, bool | None]] = []
    anchored = _without_standalone(group)
    for source, item in [(group, i) for i in _LIMITS] + [(anchored, i) for i in _ANCHOR_LIMITS]:
        low, high = item.valid
        if values := _values(source, item.attribute, low, high):
            value, limit = item.combine(values), getattr(thresholds, item.threshold)
            bad = {"below": value < limit, "above": value > limit, "at least": value >= limit}
            found.append((item.check, bad[item.bad_if]))
    for check, attribute in _FLAGS:
        if states := truth_values(group, attribute):
            found.append((check, any(states)))
    found += [
        ("bler_check", _many_block_errors(group, thresholds)),
        ("load_check", _full_with_users(group, thresholds)),
        ("load_check", _many_slow_users(group, thresholds)),
        ("link_adaptation_check", _slow_despite_good_signal(group, "dl_mcs", thresholds.low_mcs, thresholds)),
        ("cqi_check", _slow_despite_good_signal(group, "cqi", thresholds.low_cqi, thresholds)),
        ("split_check", _slow_despite_good_signal(
            anchored, "nr_traffic_share_pct", thresholds.low_nr_share_pct, thresholds
        )),
        ("carrier_check", _carriers_missing(group)),
        ("branch_check", _branches_differ(group, thresholds.branch_imbalance_db)),
        ("traffic_check", _traffic_collapsed(group, thresholds.low_traffic_pct)),
        ("low_tilt_check", _too_little_tilt(group, thresholds.low_total_downtilt_deg)),
        ("sector_swap_check", _served_from_behind(group, thresholds.wrong_direction_deg)),
        ("uplink_gap_check", _gap_above(
            group, "serving_ss_sinr_db", "ul_sinr_db", thresholds.uplink_gap_db
        )),
        ("balance_check", _gap_above(
            group, "prb_utilization_pct", "neighbor_prb_utilization_pct", thresholds.load_gap_pct
        )),
        ("microwave_check", _gap_above(
            group, "microwave_normal_rx_dbm", "microwave_rx_dbm", thresholds.microwave_fade_db
        )),
        ("pci_confusion_check", _neighbors_share_pci(group)),
        ("overlap_check", _no_dominant_cell(group, thresholds)),
        ("rate_cap_check", _limit_reached(group, "rate_limit_mbps", thresholds.near_limit_pct)),
        ("subscription_check", _limit_reached(group, "subscription_limit_mbps", thresholds.near_limit_pct)),
        ("phone_check", _limit_reached(group, "ue_max_throughput_mbps", thresholds.near_limit_pct)),
        ("power_check", _low_voltage(group, thresholds.low_supply_voltage_v)),
        ("software_check", _slower_since_upgrade(group, thresholds.upgrade_loss_pct)),
        ("packet_setting_check", _wrong_packet_settings(group)),
        ("blocked_path_check", _weak_but_close(group, thresholds)),
        ("neighbor_load_check", _strong_but_disturbed(group, thresholds)),
        ("pim_check", _interference_follows_load(group, thresholds)),
        ("external_check", _interference_from_outside(group, thresholds)),
        ("ducting_check", _interference_fades_over_symbols(group, thresholds)),
    ]
    found += [(alarm.check, True) for alarm in find_alarms(group) if alarm.check]
    checks: dict[str, bool] = {}
    for name, result in found:
        if result is not None:
            checks[name] = checks.get(name, False) or result
    if (differences := find_plan_differences(group)) is not None:
        checks["plan_check"] = bool(differences)
    return checks


def _values(group: EvidenceGroup, key: str, low: float = 0.0, high: float = math.inf) -> list[float]:
    """Collect the numbers of one attribute that lie in the valid range."""
    return [v for v in numeric_values(group, key) if low <= v <= high]


def _is_standalone(evidence: Evidence) -> bool | None:
    """Read how 5G is run in one record, or ``None`` if that is not stated."""
    raw = evidence.get("deployment_mode")
    if raw is None:
        return None
    text = "".join(c for c in str(raw).casefold() if c.isalnum())
    if text in _STANDALONE or text in _NON_STANDALONE:
        return text in _STANDALONE
    logger.warning("Ignoring deployment_mode=%r for entity %s: not SA or NSA", raw, evidence.entity_id)
    return None


def _without_standalone(group: EvidenceGroup) -> EvidenceGroup:
    """Leave out the records of standalone 5G, which has no 4G anchor.

    One cell can serve both kinds of users, so a record's own mode counts
    first. A record without one follows its cell if that is only standalone.
    """
    modes = [_is_standalone(evidence) for evidence in group.evidences]
    by_entity: dict[str, set[bool]] = {}
    for evidence, mode in zip(group.evidences, modes, strict=True):
        if mode is not None:
            by_entity.setdefault(evidence.entity_id, set()).add(mode)
    return _group([
        evidence
        for evidence, mode in zip(group.evidences, modes, strict=True)
        if not (mode if mode is not None else by_entity.get(evidence.entity_id) == {True})
    ])


def _many_block_errors(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Average the block error rate over the records with traffic.

    An almost idle cell sends so few blocks that the rate says nothing: real
    measurements show up to 100% there. Without load data, all records count.
    """
    rates = []
    for evidence in group.evidences:
        load = _one(evidence, "prb_utilization_pct")
        if not load or load[0] >= thresholds.min_prb_for_bler_pct:
            rates += [rate for rate in _one(evidence, "dl_bler_pct") if 0 <= rate <= 100]
    return mean(rates) > thresholds.high_bler_pct if rates else None


def _full_with_users(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Nearly all resource blocks are in use, and not just by one user.

    One large download can fill a cell on its own, which is no overload.
    Without a user count, the load alone decides.
    """
    load, users = _values(group, "prb_utilization_pct", 0, 100), _values(group, "active_users")
    if not load:
        return None
    alone = bool(users) and mean(users) < thresholds.min_users_for_overload
    return mean(load) > thresholds.high_prb_utilization_pct and not alone


def _many_slow_users(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Many users share the cell and each gets little, even if it is not full.

    Usual values of the same cell and time of day are the better comparison.
    Without them, fixed limits apply.
    """
    users, speed = _values(group, "active_users"), _values(group, "downlink_throughput_mbps")
    if not users or not speed:
        return None
    usual_users = _values(group, "usual_active_users")
    usual_speed = _values(group, "usual_downlink_throughput_mbps")
    many, slow = thresholds.many_active_users, thresholds.slow_user_mbps
    if usual_users and mean(usual_users) > 0:
        many = mean(usual_users) * (1 + thresholds.more_users_pct / 100)
    if usual_speed and mean(usual_speed) > 0:
        slow = mean(usual_speed) * (1 - thresholds.slower_user_pct / 100)
    # A few more users in a quiet cell are not a crowd.
    if mean(users) < max(many, thresholds.min_users_for_overload) or mean(speed) >= slow:
        return False
    # Something else explains the low speed: free capacity points to a limit
    # behind the radio, and a poor signal slows down each user.
    load = _values(group, "prb_utilization_pct", 0, 100)
    signal = _values(group, "serving_ss_rsrp_dbm", -156, -31)
    sinr = numeric_values(group, "serving_ss_sinr_db")
    return not (
        (load and mean(load) < thresholds.min_prb_for_crowd_pct)
        or (signal and mean(signal) < thresholds.weak_rsrp_dbm)
        or (sinr and mean(sinr) < thresholds.low_sinr_db)
    )


def _slow_despite_good_signal(
    group: EvidenceGroup, attribute: str, limit: float, thresholds: DiagnosticThresholds
) -> bool | None:
    """A low value is normal with a poor signal, but not with a good one."""
    sinr, values = numeric_values(group, "serving_ss_sinr_db"), _values(group, attribute)
    if not sinr or not values:
        return None
    return mean(sinr) >= thresholds.good_sinr_db and mean(values) < limit


def _gap_above(group: EvidenceGroup, first: str, second: str, limit: float) -> bool | None:
    """True if the first value exceeds the second by more than ``limit``."""
    high, low = numeric_values(group, first), numeric_values(group, second)
    return mean(high) - mean(low) > limit if high and low else None


def _limit_reached(group: EvidenceGroup, attribute: str, near_pct: float) -> bool | None:
    """True if the user gets nearly all that a speed limit allows."""
    speed, limits = _values(group, "downlink_throughput_mbps"), _values(group, attribute)
    return mean(speed) >= min(limits) * near_pct / 100 if speed and limits and min(limits) > 0 else None


def _too_little_tilt(group: EvidenceGroup, limit: float) -> bool | None:
    """Needs both tilts, because one that is missing could be the larger."""
    by_entity: dict[str, list[Evidence]] = {}
    for evidence in group.evidences:
        by_entity.setdefault(evidence.entity_id, []).append(evidence)
    totals = []
    for evidences in by_entity.values():
        single = _group(evidences)
        mechanical = _values(single, "mechanical_downtilt_deg", -90, 90)
        digital = _values(single, "digital_tilt_deg", -90, 90)
        if mechanical and digital:
            totals.append(max(mechanical) + max(digital))
    return min(totals) < limit if totals else None


def _served_from_behind(group: EvidenceGroup, limit: float) -> bool | None:
    """Compare where the users are with where the antenna points."""
    azimuths = {e.entity_id: v[0] for e in group.evidences if (v := _one(e, "mechanical_azimuth_deg"))}
    angles = []
    for evidence in group.evidences:
        bearing = _one(evidence, "ue_bearing_deg")
        if bearing and evidence.entity_id in azimuths:
            turn = abs(bearing[0] - azimuths[evidence.entity_id]) % 360
            angles.append(min(turn, 360 - turn))
    return mean(angles) > limit if angles else None


def _neighbors_share_pci(group: EvidenceGroup) -> bool | None:
    """True if a record lists the same PCI for two neighbors."""
    lists = [_one(e, "neighbor_pcis") for e in group.evidences]
    return any(len(set(pcis)) < len(pcis) for pcis in lists) if any(lists) else None


def _no_dominant_cell(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Count the neighbors that are about as strong as the serving cell."""
    counts = []
    for evidence in group.evidences:
        serving, neighbors = _one(evidence, "serving_ss_rsrp_dbm"), _one(evidence, "neighbor_rsrp_dbm")
        if serving and neighbors:
            counts.append(sum(n >= serving[0] - thresholds.overlap_margin_db for n in neighbors))
    return mean(counts) >= thresholds.overlapping_neighbor_limit if counts else None


def _low_voltage(group: EvidenceGroup, limit: float) -> bool | None:
    """Sites often run on -48 V, so the sign is ignored."""
    volts = [abs(v) for v in numeric_values(group, "supply_voltage_v")]
    return min(volts) < limit if volts else None


def _slower_since_upgrade(group: EvidenceGroup, limit_pct: float) -> bool | None:
    """Compare the throughput with the value before the last upgrade."""
    now = _values(group, "downlink_throughput_mbps")
    before = _values(group, "throughput_before_upgrade_mbps")
    return mean(now) < mean(before) * (1 - limit_pct / 100) if now and before else None


def _weak_but_close(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Near the site the signal should be strong unless something is in between."""
    signal, distance = _values(group, "serving_ss_rsrp_dbm", -156, -31), _values(group, "ue_distance_km")
    if not signal or not distance:
        return None
    return mean(signal) < thresholds.weak_rsrp_dbm and max(distance) <= thresholds.close_distance_km


def _strong_but_disturbed(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """A strong signal with poor quality, while the neighbors are busy."""
    signal = _values(group, "serving_ss_rsrp_dbm", -156, -31)
    sinr = numeric_values(group, "serving_ss_sinr_db")
    load = _values(group, "neighbor_prb_utilization_pct", 0, 100)
    if not signal or not sinr or not load:
        return None
    return (
        mean(signal) >= thresholds.strong_rsrp_dbm
        and mean(sinr) < thresholds.low_sinr_db
        and mean(load) > thresholds.busy_neighbor_pct
    )


def _load_correlation(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> float | None:
    """Correlate uplink interference with the cell's own load.

    Returns ``None`` if there are too few records with both values, or if the
    load hardly changes, because then nothing can be concluded.
    """
    pairs = []
    for evidence in group.evidences:
        load, noise = _one(evidence, "prb_utilization_pct"), _one(evidence, "ul_interference_dbm")
        if load and noise and 0 <= load[0] <= 100 and -140 <= noise[0] <= 0:
            pairs.append((load[0], noise[0]))
    loads, noises = [p[0] for p in pairs], [p[1] for p in pairs]
    if len(pairs) < max(3, thresholds.min_interference_samples) or max(loads) - min(loads) < 20:
        return None
    # Constant interference does not follow the load at all.
    return correlation(loads, noises) if max(noises) > min(noises) else 0.0


def _peak_is_high(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool:
    """True if the uplink interference exceeds its limit at least once."""
    noise = _values(group, "ul_interference_dbm", -140, 0)
    return bool(noise) and max(noise) > thresholds.high_ul_interference_dbm


def _interference_follows_load(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Intermodulation is made by the cell's own signal, so it follows it."""
    value = _load_correlation(group, thresholds)
    if value is None:
        return None
    return value >= thresholds.follows_load_correlation and _peak_is_high(group, thresholds)


def _symbol_slope(group: EvidenceGroup) -> float | None:
    """How much stronger the interference is in the first uplink symbols than
    in the last ones."""
    slopes = []
    for evidence in group.evidences:
        levels = [v for v in _one(evidence, "ul_interference_by_symbol_dbm") if -140 <= v <= 0]
        if len(levels) >= 6:
            third = len(levels) // 3
            slopes.append(mean(levels[:third]) - mean(levels[-third:]))
    return mean(slopes) if slopes else None


def _interference_fades_over_symbols(
    group: EvidenceGroup, thresholds: DiagnosticThresholds
) -> bool | None:
    """Late signals from distant cells hit the first uplink symbols most."""
    slope = _symbol_slope(group)
    if slope is None:
        return None
    peaks = [max(v) for e in group.evidences if (v := _one(e, "ul_interference_by_symbol_dbm"))]
    return slope > thresholds.symbol_slope_db and max(peaks) > thresholds.high_ul_interference_dbm


def _interference_from_outside(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> bool | None:
    """Conclude an external source only after ruling out the known ones.

    This needs data about load, timing and symbols. If any is missing, the
    general finding of high uplink interference has to do.
    """
    value, slope = _load_correlation(group, thresholds), _symbol_slope(group)
    lost = truth_values(group, "sync_lost")
    if value is None or slope is None or not lost:
        return None
    return (
        # The average, because a source that is always there raises all values.
        mean(_values(group, "ul_interference_dbm", -140, 0)) > thresholds.high_ul_interference_dbm
        and abs(value) < thresholds.ignores_load_correlation
        and slope <= thresholds.symbol_slope_db
        and not any(lost)
    )


def _wrong_packet_settings(group: EvidenceGroup) -> bool | None:
    """Check the packet size and the priority marking on the transport path."""
    results = []
    size, needed = _values(group, "path_mtu_bytes", 1), _values(group, "required_mtu_bytes", 1)
    if size and needed:
        results.append(min(size) < max(needed))
    marking, expected = _values(group, "dscp", 0, 63), _values(group, "expected_dscp", 0, 63)
    if marking and expected:
        results.append(set(marking) != set(expected))
    return any(results) if results else None


def _carriers_missing(group: EvidenceGroup) -> bool | None:
    """Compare the carriers in use with the number that should be."""
    active = numeric_values(group, "active_carriers")
    expected = numeric_values(group, "expected_carriers")
    return mean(active) < min(expected) if active and expected else None


def _branches_differ(group: EvidenceGroup, limit: float) -> bool | None:
    """The branches of one antenna should receive about equally well."""
    levels = [_one(evidence, "branch_rssi_dbm") for evidence in group.evidences]
    spreads = [max(values) - min(values) for values in levels if len(values) > 1]
    return max(spreads) > limit if spreads else None


def _traffic_collapsed(group: EvidenceGroup, limit_pct: float) -> bool | None:
    """A sleeping cell raises no alarm, but its traffic almost stops."""
    traffic = [v for v in numeric_values(group, "cell_traffic_gb") if v >= 0]
    usual = [v for v in numeric_values(group, "usual_cell_traffic_gb") if v > 0]
    return mean(traffic) < mean(usual) * limit_pct / 100 if traffic and usual else None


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


def _one(evidence: Evidence, key: str) -> list[float]:
    """Return the usable numbers of one attribute in one record. The value
    can be a single number or a list."""
    raw = evidence.get(key)
    if raw is None:
        return []  # By far the most common case in long recordings.
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    return numeric_values(_group([replace(evidence, attributes={key: item}) for item in items]), key)

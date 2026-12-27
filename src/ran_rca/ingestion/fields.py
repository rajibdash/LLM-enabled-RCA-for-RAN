# Author: Rajib Dash
"""The field names this project understands, and what their values look like.

Used to warn about likely mistakes in the data. A misspelled field or a wrong
unit would otherwise look like a healthy cell. Nothing is changed or left out
here, and the warnings do not affect the diagnosis.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from difflib import get_close_matches
from statistics import median

from ran_rca.common.models import Evidence
from ran_rca.common.numbers import to_number

logger = logging.getLogger(__name__)

_ANY = (float("-inf"), float("inf"))
_POSITIVE = (0.0, float("inf"))
_PERCENT = (0.0, 100.0)
_SPEED = (0.0, 100_000.0)

#: Every field that is read, with the range of believable values. Fields that
#: hold text, lists of numbers without a unit, or true/false have none.
KNOWN_FIELDS: dict[str, tuple[float, float] | None] = {
    # Radio measurements
    "serving_ss_rsrp_dbm": (-156, -31),
    "neighbor_rsrp_dbm": (-156, -31),
    "branch_rssi_dbm": (-156, 0),
    "serving_ss_sinr_db": (-50, 60),
    "ul_sinr_db": (-50, 60),
    "ul_interference_dbm": (-140, 0),
    "ul_interference_by_symbol_dbm": (-140, 0),
    "dl_bler_pct": _PERCENT,
    "rlc_retransmission_pct": _PERCENT,
    "dl_mcs": (0, 31),
    "cqi": (0, 15),
    "cqi_age_ms": _POSITIVE,
    "mimo_rank": (1, 64),
    "beam_failure_count": _POSITIVE,
    # Load and traffic
    "scheduled_rbs": _POSITIVE,
    "carrier_rbs": _POSITIVE,
    "prb_utilization_pct": _PERCENT,
    "neighbor_prb_utilization_pct": _PERCENT,
    "pdcch_utilization_pct": _PERCENT,
    "pucch_utilization_pct": _PERCENT,
    "prach_failure_pct": _PERCENT,
    "nr_traffic_share_pct": _PERCENT,
    "active_users": _POSITIVE,
    "usual_active_users": _POSITIVE,
    "cell_traffic_gb": _POSITIVE,
    "usual_cell_traffic_gb": _POSITIVE,
    "active_carriers": _POSITIVE,
    "expected_carriers": _POSITIVE,
    # Speed for each user
    "downlink_throughput_mbps": _SPEED,
    "usual_downlink_throughput_mbps": _SPEED,
    "neighbor_throughput_mbps": _SPEED,
    "throughput_before_upgrade_mbps": _SPEED,
    "rate_limit_mbps": _SPEED,
    "subscription_limit_mbps": _SPEED,
    "ue_max_throughput_mbps": _SPEED,
    "ue_throttled": None,
    # 4G anchor cell of non-standalone 5G
    "deployment_mode": None,
    "anchor_rsrp_dbm": (-156, -44),
    "anchor_sinr_db": (-50, 60),
    "anchor_prb_utilization_pct": _PERCENT,
    "anchor_handover_count": _POSITIVE,
    "anchor_rlf_count": _POSITIVE,
    "nr_addition_failure_pct": _PERCENT,
    "nr_leg_failure_count": _POSITIVE,
    # Position and mobility
    "ue_speed_kmh": (0, 1000),
    "ue_distance_km": (0, 300),
    "ue_bearing_deg": (-360, 360),
    "handover_count": _POSITIVE,
    "handover_failure_pct": _PERCENT,
    "rlf_count": _POSITIVE,
    "missing_neighbor_count": _POSITIVE,
    # Cell and antenna
    "serving_pci": (0, 1007),
    "neighbor_pcis": (0, 1007),
    "pci_mod_collision": None,
    "serving_gnodeb_id": None,
    "site_id": None,
    "connected_to": None,
    "beam_scenario": None,
    # 255 is a common code for "default" and is ignored by the checks.
    "mechanical_downtilt_deg": (-90, 255),
    "digital_tilt_deg": (-90, 255),
    "mechanical_azimuth_deg": (-360, 360),
    "vertical_beamwidth_deg": (0, 360),
    "antenna_height_m": (0, 1000),
    # Equipment
    "vswr": (1, float("inf")),
    "unit_temperature_c": (-60, 200),
    "supply_voltage_v": _ANY,
    "baseband_load_pct": _PERCENT,
    "license_usage_pct": _POSITIVE,
    "son_change_count": _POSITIVE,
    "sync_lost": None,
    "energy_saving_active": None,
    "hardware_alarm": None,
    "on_battery": None,
    "software_crashed": None,
    # Standard alarms
    "oran_fault_id": None,
    "probable_cause": None,
    "alarm_severity": None,
    "alarm_cleared": None,
    "alarm_source": None,
    # Transport, core and service
    "backhaul_packet_loss_pct": _PERCENT,
    "backhaul_utilization_pct": _PERCENT,
    "backhaul_delay_ms": _POSITIVE,
    "backhaul_jitter_ms": _POSITIVE,
    "fronthaul_error_count": _POSITIVE,
    "fronthaul_utilization_pct": _PERCENT,
    "microwave_rx_dbm": (-150, 50),
    "microwave_normal_rx_dbm": (-150, 50),
    "path_mtu_bytes": _POSITIVE,
    "required_mtu_bytes": _POSITIVE,
    "dscp": None,
    "expected_dscp": None,
    "core_load_pct": _PERCENT,
    "server_delay_ms": _POSITIVE,
    "tcp_retransmission_pct": _PERCENT,
}

#: Values that are usually well above 1 percent. If none is, they may be
#: shares from 0 to 1. Error rates are left out, because 0.5% is normal there.
_NOT_SHARES = frozenset(
    name
    for name in KNOWN_FIELDS
    if name.endswith(("_utilization_pct", "_load_pct", "_usage_pct", "_share_pct"))
)

#: Any setting can be compared with its planned value.
_PLANNED = "planned_"


def _unknown(name: str, names: set[str]) -> bool:
    """True if nothing reads this field. A setting of any name can be
    compared with its plan, so such a pair is known."""
    base = name.removeprefix(_PLANNED)
    paired = base in names and _PLANNED + base in names
    return base not in KNOWN_FIELDS and not paired


def warn_about_fields(evidences: Iterable[Evidence], seen: set[str] | None = None) -> None:
    """Log likely mistakes in names and units, once for each field.

    ``seen`` holds the fields already reported, for feeds that call this
    again and again.
    """
    seen = set() if seen is None else seen
    evidences = list(evidences)
    names = {name for evidence in evidences for name in evidence.attributes}

    unknown = sorted(name for name in names - seen if _unknown(name, names))
    if unknown:
        seen.update(unknown)
        texts = []
        for name in unknown:
            similar = get_close_matches(name, KNOWN_FIELDS, n=1, cutoff=0.8)
            texts.append(f"{name} (did you mean {similar[0]}?)" if similar else name)
        logger.warning("No check uses these fields: %s", ", ".join(texts))

    for name in sorted(names - seen):
        limits = KNOWN_FIELDS.get(name)
        if limits is None:
            continue
        values = _numbers(evidences, name)
        odd = [value for value in values if not limits[0] <= value <= limits[1]]
        if odd:
            seen.add(name)
            logger.warning(
                "%s has values that are not believable, such as %g; expected %g to %g. Check the unit",
                name, odd[0], *limits,
            )
        elif name in _NOT_SHARES and len(values) >= 5 and max(values) <= 1 and median(values) >= 0.05:
            seen.add(name)
            logger.warning(
                "%s is never above 1. If it is a share from 0 to 1, multiply it by 100", name
            )


def _numbers(evidences: list[Evidence], name: str) -> list[float]:
    """Collect the numbers of one field, also from lists. Text that is not a
    number is reported elsewhere."""
    numbers = []
    for evidence in evidences:
        raw = evidence.get(name)
        for item in raw if isinstance(raw, (list, tuple)) else [raw]:
            try:
                numbers.append(to_number(item))
            except (TypeError, ValueError, OverflowError):
                continue
    return numbers


def warn_about_names(evidences: Iterable[Evidence]) -> None:
    """Log entities whose names differ only in upper and lower case.

    They stay separate, because some networks may really use both names.
    """
    spellings: dict[str, set[str]] = {}
    for evidence in evidences:
        name = str(evidence.entity_id)
        spellings.setdefault(name.casefold(), set()).add(name)
    similar = [" and ".join(sorted(names)) for names in spellings.values() if len(names) > 1]
    if similar:
        logger.warning("Entities whose names differ only in case are kept apart: %s", "; ".join(similar))

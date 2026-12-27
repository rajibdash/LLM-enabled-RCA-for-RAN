# Author: Rajib Dash
"""Catalogue of root causes and the diagnostic check that points to each.

M1 to M7 follow the paper's sample case. The paper also counts an eighth
candidate, M8, without describing it; here M8 is this project's own
transport cause. R1 to R57 are not from the paper at all.
"""
from __future__ import annotations

from collections.abc import Iterable

from ran_rca.common.models import EvidenceLayer

# Mapping of check name -> (hypothesis code, description, layer, kb tag)
CHECK_TO_CAUSE = {
    "speed_check": (
        "M4",
        "Excessive UE mobility speed degrades throughput",
        EvidenceLayer.MAC_RLC,
        "mobility",
    ),
    "low_rb_check": (
        "M1",
        "Insufficient scheduled resource blocks",
        EvidenceLayer.MAC_RLC,
        "scheduling",
    ),
    "handover_check": (
        "M2",
        "Frequent handovers destabilize the connection",
        EvidenceLayer.RRC,
        "handover",
    ),
    "distance_check": (
        "M6",
        "Serving cell coverage overshoot",
        EvidenceLayer.PHYSICAL,
        "overshoot",
    ),
    "downtilt_check": (
        "M3",
        "Aggressive serving-cell downtilt causes edge coverage loss",
        EvidenceLayer.PHYSICAL,
        "downtilt",
    ),
    "interference_check": (
        "M5",
        "PCI collision causes neighbor-cell interference",
        EvidenceLayer.PHYSICAL,
        "interference",
    ),
    "neighbor_check": (
        "M7",
        "A neighboring cell provides higher throughput",
        EvidenceLayer.PHYSICAL,
        "neighbor_selection",
    ),
    "transport_check": (
        "M8",
        "Transport-layer bottleneck affecting radio KPIs",
        EvidenceLayer.TRANSPORT,
        "transport",
    ),
    "sinr_check": (
        "R1",
        "Low SINR limits the radio link",
        EvidenceLayer.PHYSICAL,
        "sinr",
    ),
    "bler_check": (
        "R2",
        "High block error rate causes retransmissions",
        EvidenceLayer.MAC_RLC,
        "bler",
    ),
    "rank_check": (
        "R3",
        "Low MIMO rank limits parallel data streams",
        EvidenceLayer.PHYSICAL,
        "mimo",
    ),
    "vswr_check": (
        "R4",
        "High VSWR points to an antenna or feeder fault",
        EvidenceLayer.PHYSICAL,
        "vswr",
    ),
    "rlf_check": (
        "R5",
        "Radio link failures interrupt the connection",
        EvidenceLayer.RRC,
        "radio_link_failure",
    ),
    "coverage_check": (
        "R6",
        "Weak coverage at the user's position",
        EvidenceLayer.PHYSICAL,
        "weak_coverage",
    ),
    "load_check": (
        "R7",
        "The cell is overloaded",
        EvidenceLayer.MAC_RLC,
        "cell_load",
    ),
    "pdcch_check": (
        "R8",
        "Control channel shortage limits scheduling",
        EvidenceLayer.MAC_RLC,
        "control_channel",
    ),
    "uplink_noise_check": (
        "R9",
        "High uplink interference",
        EvidenceLayer.PHYSICAL,
        "uplink_interference",
    ),
    "sync_check": (
        "R10",
        "Lost time synchronization causes interference between cells",
        EvidenceLayer.PHYSICAL,
        "synchronization",
    ),
    "handover_failure_check": (
        "R11",
        "Failed handovers interrupt the connection",
        EvidenceLayer.RRC,
        "handover_failure",
    ),
    "neighbor_list_check": (
        "R12",
        "Missing neighbor relations prevent handovers",
        EvidenceLayer.RRC,
        "neighbor_relation",
    ),
    "link_adaptation_check": (
        "R13",
        "Low modulation despite a good signal",
        EvidenceLayer.MAC_RLC,
        "link_adaptation",
    ),
    "carrier_check": (
        "R14",
        "Fewer carriers in use than expected",
        EvidenceLayer.RRC,
        "carrier_aggregation",
    ),
    "branch_check": (
        "R15",
        "Unequal antenna branches point to a failed branch",
        EvidenceLayer.PHYSICAL,
        "antenna_branch",
    ),
    # Causes that can show up at any layer have the layer UNKNOWN.
    "traffic_check": (
        "R16",
        "Traffic has almost stopped, as in a sleeping cell",
        EvidenceLayer.UNKNOWN,
        "sleeping_cell",
    ),
    "energy_saving_check": (
        "R17",
        "Energy saving has switched off capacity",
        EvidenceLayer.UNKNOWN,
        "energy_saving",
    ),
    "plan_check": (
        "R18",
        "Settings differ from the network plan",
        EvidenceLayer.UNKNOWN,
        "network_plan",
    ),
    "backhaul_check": (
        "R19",
        "Backhaul congestion or packet loss",
        EvidenceLayer.TRANSPORT,
        "backhaul",
    ),
    "low_tilt_check": (
        "R20",
        "Too little downtilt spreads the signal too far",
        EvidenceLayer.PHYSICAL,
        "low_downtilt",
    ),
    "sector_swap_check": (
        "R21",
        "Users are served from the wrong direction, as with swapped sectors",
        EvidenceLayer.PHYSICAL,
        "swapped_sectors",
    ),
    "uplink_gap_check": (
        "R22",
        "The uplink is much weaker than the downlink",
        EvidenceLayer.PHYSICAL,
        "uplink_coverage",
    ),
    "beam_check": (
        "R23",
        "Repeated beam failures",
        EvidenceLayer.PHYSICAL,
        "beam_management",
    ),
    "pci_confusion_check": (
        "R24",
        "Two neighbors share one PCI, so handovers can go to the wrong cell",
        EvidenceLayer.PHYSICAL,
        "pci_confusion",
    ),
    "overlap_check": (
        "R25",
        "Too many cells are almost equally strong",
        EvidenceLayer.PHYSICAL,
        "overlapping_coverage",
    ),
    "uplink_control_check": (
        "R26",
        "Uplink control or random access channels are short",
        EvidenceLayer.MAC_RLC,
        "uplink_control_channel",
    ),
    "rate_cap_check": (
        "R27",
        "A scheduler, QoS or slice limit is reached",
        EvidenceLayer.MAC_RLC,
        "rate_limit",
    ),
    "baseband_check": (
        "R28",
        "Baseband processing or license capacity is used up",
        EvidenceLayer.UNKNOWN,
        "baseband_capacity",
    ),
    "cqi_check": (
        "R29",
        "Channel quality reports are late or too low",
        EvidenceLayer.MAC_RLC,
        "channel_quality_report",
    ),
    "rlc_check": (
        "R30",
        "Many RLC retransmissions",
        EvidenceLayer.MAC_RLC,
        "rlc_retransmission",
    ),
    "split_check": (
        "R31",
        "Too little traffic uses 5G despite a good signal",
        EvidenceLayer.RRC,
        "dual_connectivity_split",
    ),
    "balance_check": (
        "R32",
        "A neighbor cell has much more free capacity",
        EvidenceLayer.RRC,
        "load_balancing",
    ),
    "hardware_check": (
        "R33",
        "The site reports a hardware fault",
        EvidenceLayer.UNKNOWN,
        "hardware_fault",
    ),
    "temperature_check": (
        "R34",
        "The equipment is overheating",
        EvidenceLayer.UNKNOWN,
        "overheating",
    ),
    "power_check": (
        "R35",
        "The site has a power supply problem",
        EvidenceLayer.UNKNOWN,
        "power_supply",
    ),
    "software_check": (
        "R36",
        "Software or its files are faulty, or performance fell after an upgrade",
        EvidenceLayer.UNKNOWN,
        "software_fault",
    ),
    "son_check": (
        "R37",
        "Automatic optimization keeps changing settings",
        EvidenceLayer.UNKNOWN,
        "self_optimization",
    ),
    "backhaul_delay_check": (
        "R38",
        "High backhaul delay or jitter",
        EvidenceLayer.TRANSPORT,
        "backhaul_delay",
    ),
    "fronthaul_check": (
        "R39",
        "Fronthaul errors or too little capacity",
        EvidenceLayer.TRANSPORT,
        "fronthaul",
    ),
    "packet_setting_check": (
        "R40",
        "Wrong MTU size or QoS marking in transport",
        EvidenceLayer.TRANSPORT,
        "mtu_or_marking",
    ),
    "microwave_check": (
        "R41",
        "The microwave link is fading",
        EvidenceLayer.TRANSPORT,
        "microwave_fading",
    ),
    "core_check": (
        "R42",
        "The core network is overloaded",
        EvidenceLayer.CORE,
        "core_overload",
    ),
    "subscription_check": (
        "R43",
        "The speed limit of the subscription is reached",
        EvidenceLayer.UNKNOWN,
        "subscription_limit",
    ),
    "server_check": (
        "R44",
        "The server or its connection is slow",
        EvidenceLayer.SERVICE,
        "slow_server",
    ),
    "phone_check": (
        "R45",
        "The phone limits the speed",
        EvidenceLayer.UNKNOWN,
        "phone_limit",
    ),
    "blocked_path_check": (
        "R46",
        "The signal path is blocked, for example by a building or trees",
        EvidenceLayer.PHYSICAL,
        "blocked_path",
    ),
    "neighbor_load_check": (
        "R47",
        "Busy neighbor cells on the same frequency interfere",
        EvidenceLayer.PHYSICAL,
        "neighbor_load",
    ),
    "pim_check": (
        "R48",
        "Passive intermodulation: uplink interference rises with the cell's own load",
        EvidenceLayer.PHYSICAL,
        "passive_intermodulation",
    ),
    "external_check": (
        "R49",
        "An external source interferes with the uplink",
        EvidenceLayer.PHYSICAL,
        "external_interference",
    ),
    "ducting_check": (
        "R50",
        "Atmospheric ducting brings in signals from distant cells",
        EvidenceLayer.PHYSICAL,
        "atmospheric_ducting",
    ),
    "unit_locked_check": (
        "R51",
        "The radio unit has been locked by an operator",
        EvidenceLayer.UNKNOWN,
        "unit_locked",
    ),
    "link_alarm_check": (
        "R52",
        "The equipment reports a faulty transmission link",
        EvidenceLayer.TRANSPORT,
        "link_alarm",
    ),
    "site_check": (
        "R53",
        "Conditions at the site are harmful, such as fire, water, ice or cold",
        EvidenceLayer.UNKNOWN,
        "site_conditions",
    ),
    "anchor_signal_check": (
        "R54",
        "The signal of the 4G anchor cell is weak or disturbed",
        EvidenceLayer.PHYSICAL,
        "anchor_signal",
    ),
    "anchor_load_check": (
        "R55",
        "The 4G anchor cell is overloaded",
        EvidenceLayer.MAC_RLC,
        "anchor_load",
    ),
    "nr_addition_check": (
        "R56",
        "5G cannot be added to the 4G connection, or is often lost",
        EvidenceLayer.RRC,
        "nr_addition",
    ),
    "anchor_change_check": (
        "R57",
        "The 4G anchor connection changes or fails often",
        EvidenceLayer.RRC,
        "anchor_change",
    ),
}

#: Checks this project adds to the paper's causes. They are left out of the
#: paper's decision path, and appear in results only if they were measured.
ADDED_CHECKS = frozenset(name for name, cause in CHECK_TO_CAUSE.items() if cause[0].startswith("R"))

#: Checks whose finding is often the effect of another fault. For example,
#: too much downtilt lowers the SINR. They do not weaken a root cause.
SYMPTOM_CHECKS = frozenset(
    {
        "sinr_check",
        "bler_check",
        "rank_check",
        "rlf_check",
        "coverage_check",
        "uplink_noise_check",
        "handover_failure_check",
        "beam_check",
        "rlc_check",
        "uplink_gap_check",
        "nr_addition_check",
    }
)

#: Measured transport faults. Each says more than M8, which is only a hint.
TRANSPORT_FAULTS = frozenset(
    {
        "backhaul_check",
        "backhaul_delay_check",
        "fronthaul_check",
        "packet_setting_check",
        "microwave_check",
        "link_alarm_check",
    }
)

#: Checks that often describe one and the same fault from different sides.
#: They support each other instead of competing. A check can be in several
#: sets: a hardware alarm fits both overheating and a power problem.
SAME_FAULT = (
    # The cell or its processing is busy.
    frozenset(
        {
            "low_rb_check",
            "load_check",
            "pdcch_check",
            "uplink_control_check",
            "baseband_check",
            "balance_check",
        }
    ),
    # The cell reaches too far.
    frozenset({"distance_check", "low_tilt_check", "overlap_check"}),
    # The data rate does not follow the signal quality.
    frozenset({"link_adaptation_check", "cqi_check"}),
    # The antenna line or radio unit is damaged.
    frozenset({"hardware_check", "vswr_check", "branch_check"}),
    frozenset({"hardware_check", "temperature_check"}),
    frozenset({"hardware_check", "power_check"}),
    # A bad connector reflects power and causes intermodulation.
    frozenset({"vswr_check", "pim_check"}),
    # Neighbor cells disturb each other.
    frozenset({"overlap_check", "neighbor_load_check"}),
    # Carriers have been switched off.
    frozenset({"energy_saving_check", "carrier_check"}),
    frozenset({"unit_locked_check", "carrier_check"}),
    # The link behind the site is too slow.
    frozenset({"backhaul_check", "backhaul_delay_check", "microwave_check", "link_alarm_check"}),
    frozenset({"fronthaul_check", "link_alarm_check"}),
    # The 4G connection is poor, which also interrupts 5G.
    frozenset({"anchor_signal_check", "anchor_change_check", "nr_addition_check"}),
)


def same_fault(name: str, checks: Iterable[str]) -> set[str]:
    """Return those of ``checks`` that describe the same fault as ``name``,
    including ``name`` itself if it is among them.

    Checks are also linked through a third one that is present: with a
    hardware alarm, overheating and a power problem count as one fault.
    """
    available, linked = set(checks), {name}
    while True:
        more = {other for group in SAME_FAULT if group & linked for other in group & available}
        if more <= linked:
            return linked & available
        linked |= more


def count_faults(checks: Iterable[str]) -> int:
    """Count how many separate faults the given positive checks describe."""
    remaining, faults = set(checks), 0
    while remaining:
        remaining -= same_fault(next(iter(remaining)), remaining)
        faults += 1
    return faults

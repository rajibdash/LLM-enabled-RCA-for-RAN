# Author: Rajib Dash
"""Catalogue of root causes and the diagnostic check that points to each.

M1 to M7 follow the paper's sample case. The paper also counts an eighth
candidate, M8, without describing it; here M8 is this project's own
transport cause. R1 to R19 are not from the paper at all.
"""
from __future__ import annotations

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
    # The next three can show up at any layer, so none is required.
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
    }
)

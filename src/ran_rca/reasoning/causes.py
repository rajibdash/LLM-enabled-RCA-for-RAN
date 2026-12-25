# Author: Rajib Dash
"""Catalogue of root causes and the diagnostic check that points to each.

M1 to M7 follow the paper's sample case. The paper also counts an eighth
candidate, M8, without describing it; here M8 is this project's own
transport cause. R1 to R5 are not from the paper at all.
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
}

#: Checks this project adds to the paper's causes. They are left out of the
#: paper's decision path, and appear in results only if they were measured.
ADDED_CHECKS = frozenset({"sinr_check", "bler_check", "rank_check", "vswr_check", "rlf_check"})

#: Checks whose finding is often the effect of another fault. For example,
#: too much downtilt lowers the SINR. They do not weaken a root cause.
SYMPTOM_CHECKS = frozenset({"sinr_check", "bler_check", "rank_check", "rlf_check"})

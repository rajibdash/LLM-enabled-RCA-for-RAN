# Author: Rajib Dash
"""Catalogue of root causes and the diagnostic check that points to each.

M1 to M7 follow the paper's sample case. The paper also counts an eighth
candidate, M8, without describing it; here M8 is this project's own
transport cause.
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
}

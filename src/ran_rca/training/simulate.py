# Author: Rajib Dash
"""Create simulated drive tests with a known cause.

They have the same fields as converted TeleLogs cases, so that training and
evaluation can be tried without that dataset. All values are invented, and each
case breaks exactly the rule that defines its cause. A model or rule that does
well here has therefore only learned these rules; it says nothing about real
networks.
"""
from __future__ import annotations

import random
from typing import Any

#: Causes that can be simulated: the paper's seven, and overlapping coverage
#: from other sites, which TeleLogs has as its eighth.
CAUSES = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "R25")
SECONDS = 10


def _other_pci(rng: random.Random, used: list[int]) -> int:
    """Return an identity that conflicts with none of the used ones."""
    while True:
        pci = rng.randrange(1008)
        if all(pci % 30 != other % 30 for other in used):
            return pci


def simulate_case(cause: str, rng: random.Random, name: str = "simulated") -> dict[str, Any]:
    """Return one case with ``id``, ``label`` and ``records``."""
    if cause not in CAUSES:
        raise ValueError(f"cannot simulate {cause!r}")
    pcis: list[int] = []
    for _ in range(5):
        pcis.append(_other_pci(rng, pcis))
    serving, neighbors = pcis[0], pcis[1:4]
    if cause == "M5":
        clash = [pci for pci in range(serving % 30, 1008, 30) if pci != serving]
        neighbors[rng.randrange(3)] = rng.choice(clash)
    # Values stay a little away from the limits, except for the broken rule.
    speed = rng.uniform(45, 100) if cause == "M4" else rng.uniform(0, 34)
    distance = rng.uniform(1.1, 3) if cause == "M6" else rng.uniform(0.35, 0.8)
    blocks = rng.uniform(60, 145) if cause == "M1" else rng.uniform(175, 250)
    tilts = (rng.randint(10, 16), rng.randint(12, 18)) if cause == "M3" else (
        rng.randint(1, 6), rng.randint(2, 8))
    height = rng.uniform(15, 35)
    signal = rng.uniform(-92, -75)
    gap = rng.uniform(-2, 4) if cause == "R25" else rng.uniform(9, 20)
    changes = sorted(rng.sample(range(1, SECONDS), rng.randint(3, 5) if cause == "M2" else rng.randint(0, 1)))

    records = []
    for second in range(SECONDS):
        speed_now = max(0.0, speed + rng.uniform(-4, 4))
        handovers = sum(second >= change for change in changes)
        throughput = rng.uniform(80, 560)
        record = {
            "source": "simulated",
            "entity_id": name,
            "timestamp": f"2026-01-01T00:00:{second:02d}",
            "layer": ["physical", "mac", "rrc"],
            "ue_speed_kmh": round(speed_now),
            "scheduled_rbs": round(blocks + rng.uniform(-10, 10), 1),
            "handover_count": handovers,
            "downlink_throughput_mbps": round(throughput, 2),
            "serving_pci": serving,
            "serving_ss_rsrp_dbm": round(signal + rng.uniform(-2, 2), 1),
            "serving_ss_sinr_db": round(rng.uniform(4, 18), 1),
            "neighbor_pcis": neighbors,
            "neighbor_rsrp_dbm": [round(signal - gap - i + rng.uniform(-1, 1), 1) for i in range(3)],
            "neighbor_throughput_mbps": round(
                rng.uniform(700, 1100) if cause == "M7" else throughput * rng.uniform(0.3, 0.9), 2
            ),
            "mechanical_downtilt_deg": tilts[0],
            "digital_tilt_deg": tilts[1],
            "antenna_height_m": round(height, 1),
            "ue_distance_km": round(distance + rng.uniform(-0.05, 0.05), 3),
        }
        records.append(record)
    return {"id": name, "label": cause, "records": records}


def simulate_cases(count: int, seed: int = 0) -> list[dict[str, Any]]:
    """Return ``count`` cases with every cause about equally often, shuffled.
    The same seed gives the same cases."""
    rng = random.Random(seed)
    cases = [simulate_case(CAUSES[i % len(CAUSES)], rng, f"sim-{seed}-{i}") for i in range(count)]
    rng.shuffle(cases)
    return cases

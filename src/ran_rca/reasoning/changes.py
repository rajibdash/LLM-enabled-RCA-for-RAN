# Author: Rajib Dash
"""Notice sudden changes, by comparing a cell with its own earlier values.

The diagnostic checks compare averages with fixed limits, so a sudden drop
that stays within the limits escapes them. A change shows that something
happened and when, but not why. It is therefore reported next to the causes
and does not affect their scores.

Load and throughput are left out. They jump whenever a user starts or stops a
download, which is normal.
"""
from __future__ import annotations

from datetime import datetime
from statistics import fmean, median
from typing import TYPE_CHECKING

from ran_rca.common.models import Evidence, EvidenceGroup, SuddenChange
from ran_rca.reasoning.values import numeric_values

if TYPE_CHECKING:
    from ran_rca.reasoning.checks import DiagnosticThresholds

#: The watched values: the setting with the smallest change that counts, and
#: the valid range. Numbers outside it are placeholders or errors.
_WATCHED = {
    "serving_ss_rsrp_dbm": ("sudden_change_db", -156, -31),
    "serving_ss_sinr_db": ("sudden_change_db", -50, 60),
    "ul_sinr_db": ("sudden_change_db", -50, 60),
    "ul_interference_dbm": ("sudden_change_db", -140, 0),
    "dl_bler_pct": ("sudden_change_pct", 0, 100),
}


def _series(
    evidences: list[Evidence], attribute: str, low: float, high: float, min_load: float
) -> list[tuple[datetime, float]]:
    """Return the usable values of one attribute in order of time."""
    series = []
    for evidence in evidences:
        single = EvidenceGroup(evidence.entity_id, [evidence])
        if attribute == "dl_bler_pct":
            # As in the check for block errors: meaningless without traffic.
            load = numeric_values(single, "prb_utilization_pct")
            if load and load[0] < min_load:
                continue
        series += [(evidence.timestamp, v) for v in numeric_values(single, attribute) if low <= v <= high]
    return sorted(series, key=lambda item: item[0])


def _strongest(
    series: list[tuple[datetime, float]], size: int, smallest: float, noise_factor: float
) -> tuple[datetime, float, float] | None:
    """Find the largest step between ``size`` values and the next ``size``.

    Medians are used, so that single outliers are no change. The step must
    stand out from the usual scatter, and the two levels must not overlap
    except for one outlier in five values. Otherwise values that swing back
    and forth would look like a change.
    """
    values = [value for _, value in series]
    outliers = size // 5
    best: tuple[datetime, float, float] | None = None
    widest = (0.0, False)
    for i in range(size, len(values) - size + 1):
        before, after = values[i - size : i], values[i : i + size]
        old, new = median(before), median(after)
        if abs(new - old) < smallest:
            continue
        # Medians stay the same next to the step; averages differ most at it.
        # Of equal steps, prefer the one whose first value is already changed.
        moved = abs(values[i] - new) < abs(values[i] - old)
        distance = (round(abs(fmean(after) - fmean(before)), 9), moved)
        if distance <= widest:
            continue
        lower, upper = sorted((sorted(before), sorted(after)), key=median)
        if lower[-1 - outliers] >= upper[outliers]:
            continue
        noise = max(median(abs(v - old) for v in before), median(abs(v - new) for v in after))
        if abs(new - old) >= noise_factor * noise:
            best, widest = (series[i][0], old, new), distance
    return best


def find_changes(group: EvidenceGroup, thresholds: DiagnosticThresholds) -> list[SuddenChange]:
    """Return the largest sudden change of each watched value, oldest first."""
    # Values of another entity or serving cell are no earlier values of this one.
    sources: dict[tuple[str, str], list[Evidence]] = {}
    for evidence in group.evidences:
        key = (str(evidence.entity_id), str(evidence.get("serving_pci")))
        sources.setdefault(key, []).append(evidence)

    size = max(2, int(thresholds.change_samples))
    changes = []
    for (entity, _), evidences in sources.items():
        for attribute, (setting, low, high) in _WATCHED.items():
            series = _series(evidences, attribute, low, high, thresholds.min_prb_for_bler_pct)
            found = _strongest(series, size, getattr(thresholds, setting), thresholds.change_noise_factor)
            if found:
                changes.append(SuddenChange(entity, attribute, *found))
    return sorted(changes, key=lambda change: change.timestamp)

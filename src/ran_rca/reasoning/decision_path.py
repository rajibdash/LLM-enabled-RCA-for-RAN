# Author: Rajib Dash
"""The paper's ordered decision path (Fig. 5f, Section 4.2 of the notes).

Four checks run in a fixed order. A positive check identifies its cause
and ends the path; a negative one removes that cause. If all four are
negative, the remaining causes are examined together.
"""
from __future__ import annotations

from ran_rca.reasoning.causes import ADDED_CHECKS, CHECK_TO_CAUSE

#: Step 1 checks, in the order used by the paper.
ORDERED_CHECKS = ("speed_check", "low_rb_check", "handover_check", "distance_check")


def follow_decision_path(checks: dict[str, bool]) -> dict[str, bool]:
    """Return only the check results the ordered path would look at."""
    visited: dict[str, bool] = {}
    for name in ORDERED_CHECKS:
        visited[name] = checks.get(name, False)
        if visited[name]:
            return visited
    for name in CHECK_TO_CAUSE:
        if name not in visited and name not in ADDED_CHECKS:
            visited[name] = checks.get(name, False)
    return visited


def average_candidates(total: int = 8, checks: int = len(ORDERED_CHECKS)) -> list[float]:
    """Average number of candidates left before and after each check, if
    all causes are equally likely (Fig. 5f: 8, 6.25, 4.75, 3.5, 2.5)."""
    if not 0 <= checks < total:
        raise ValueError("checks must be at least 0 and less than total")
    # After k checks, k causes would have been settled (1 candidate left);
    # for the other causes, total - k candidates remain.
    return [(k + (total - k) ** 2) / total for k in range(checks + 1)]


def remaining_causes(checks: dict[str, bool]) -> list[str]:
    """Return the cause codes left after the four ordered checks."""
    for name in ORDERED_CHECKS:
        if checks.get(name, False):
            return [CHECK_TO_CAUSE[name][0]]
    return sorted(
        cause[0]
        for name, cause in CHECK_TO_CAUSE.items()
        if name not in ORDERED_CHECKS and name not in ADDED_CHECKS
    )

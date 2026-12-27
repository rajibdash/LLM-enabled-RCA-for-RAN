# Author: Rajib Dash
"""Find faults that last only a short part of a long incident.

Most checks average a value over the whole incident. An incident ends only
when the records stop for a while, so a week of counters is one incident, and
one bad hour would disappear in the average. Every hour is therefore examined
on its own as well.
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from datetime import timedelta

from ran_rca.common.models import EvidenceGroup, RootCauseHypothesis
from ran_rca.correlation.correlator import is_standing
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.validation.validator import ScoringSettings, verify_hypotheses

#: The hours overlap: a new one starts after this part of the last. A fault
#: that starts at a quarter past is then still covered completely.
_STEPS = 4


def _pieces(group: EvidenceGroup, length: timedelta) -> Iterator[EvidenceGroup]:
    """Yield the overlapping pieces of an incident that is longer than ``length``.

    Settings such as antenna tilt apply to every piece.
    """
    facts = [e for e in group.evidences if is_standing(e)]
    events = sorted((e for e in group.evidences if not is_standing(e)), key=lambda e: e.timestamp)
    if not events or events[-1].timestamp - events[0].timestamp < length:
        return
    times = [e.timestamp for e in events]
    start, step, covered = times[0], length / _STEPS, (0, 0)
    while start + length <= times[-1] + step:
        found = (bisect_left(times, start), bisect_left(times, start + length))
        if found[0] < found[1] and found != covered:
            covered = found
            chosen = events[slice(*found)]
            yield EvidenceGroup(
                group.entity_id, facts + chosen, chosen[0].timestamp, chosen[-1].timestamp
            )
        if found[0] == found[1]:
            # Nothing here: continue at the next record instead of step by step.
            start = max(start + step, times[found[1]])
        else:
            start += step


def add_short_faults(
    hypotheses: list[RootCauseHypothesis],
    group: EvidenceGroup,
    engine: ReasoningEngine,
    scoring: ScoringSettings | None,
) -> list[RootCauseHypothesis]:
    """Add the causes that only show in some hours, with their times.

    Each is scored with the evidence of its own hour. The paper's ordered path
    is left as it is.
    """
    length = timedelta(minutes=engine.thresholds.short_fault_minutes)
    if engine.ordered or not length:
        return hypotheses
    known = {h.check for h in hypotheses if h.check}
    short: dict[str, RootCauseHypothesis] = {}
    for piece in _pieces(group, length):
        # Only the rules: a language model is asked once, about the whole.
        found = ReasoningEngine.generate_hypotheses(engine, piece)
        for item in verify_hypotheses(found, piece, scoring):
            # M8 only says that transport evidence exists, which the whole shows.
            if not item.check or item.check in known or item.check == "transport_check":
                continue
            assert piece.window_start and piece.window_end
            best = short.setdefault(item.check, item)
            periods = best.periods
            if item.score > best.score:
                item.periods, short[item.check] = periods, item
            if periods and piece.window_start <= periods[-1][1]:
                periods[-1] = (periods[-1][0], piece.window_end)
            else:
                periods.append((piece.window_start, piece.window_end))
    if short:
        # "No cause found" is no longer true.
        hypotheses = [h for h in hypotheses if h.code != "M0"]
    return hypotheses + list(short.values())

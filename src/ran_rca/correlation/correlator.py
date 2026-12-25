# Author: Rajib Dash
"""Evidence collection and correlation utilities.

Implements the "Evidence Collection and Correlation" stage described in
Section 7.2 of docs/paper/AI-ML-or-LLM-RCA.md: correlate events across time windows
and network layers/entities rather than analyzing isolated symptoms.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

from ran_rca.common.models import Evidence, EvidenceGroup, EvidenceType

#: A longer gap between two records of one entity starts a new group.
DEFAULT_TIME_WINDOW = timedelta(minutes=15)

#: Facts that stay true until they are changed, unlike alarms or KPIs.
_STANDING_TYPES = frozenset(
    {EvidenceType.CONFIGURATION, EvidenceType.TOPOLOGY, EvidenceType.ENGINEERING_PARAMETER}
)


def correlate_by_entity(
    evidences: list[Evidence],
    time_window: timedelta = DEFAULT_TIME_WINDOW,
) -> dict[str, list[EvidenceGroup]]:
    """Group evidence by ``entity_id``, then split each entity's evidence
    into time-windowed groups.

    Within an entity, evidence items are sorted by timestamp and a new
    group is started whenever the gap to the previous item exceeds
    ``time_window``. This reflects the design requirement to "align
    timestamps across telemetry sources" and "map symptoms to relevant
    network entities".
    """
    by_entity: dict[str, list[Evidence]] = {}
    for evidence in evidences:
        by_entity.setdefault(evidence.entity_id, []).append(evidence)

    result: dict[str, list[EvidenceGroup]] = {}
    for entity_id, items in by_entity.items():
        items.sort(key=lambda e: e.timestamp)
        groups: list[EvidenceGroup] = []
        current: EvidenceGroup | None = None
        for item in items:
            if current is None or (
                current.window_end is not None
                and item.timestamp - current.window_end > time_window
            ):
                current = EvidenceGroup(entity_id=entity_id)
                groups.append(current)
            current.add(item)
        result[entity_id] = groups
    return result


def _facts_in_force(facts: list[Evidence], moment: datetime) -> list[Evidence]:
    """Return the standing facts that applied at ``moment``.

    If a setting was recorded more than once, only its latest value counts.
    """
    current: list[Evidence] = []
    seen: set[str] = set()
    for fact in sorted(facts, key=lambda e: e.timestamp, reverse=True):
        if fact.timestamp > moment:
            continue
        attributes = {k: v for k, v in fact.attributes.items() if k not in seen}
        seen.update(attributes)
        if attributes or not fact.attributes:
            current.append(replace(fact, attributes=attributes))
    return current[::-1]


def is_standing(evidence: Evidence) -> bool:
    """True for settings and topology, which stay valid until changed."""
    return evidence.evidence_type in _STANDING_TYPES


def latest_window(
    evidences: list[Evidence], time_window: timedelta = DEFAULT_TIME_WINDOW
) -> EvidenceGroup:
    """Return the newest ``time_window`` of one entity's evidence, plus the
    settings in force. Used for live feeds, where records never stop.

    ``evidences`` must not be empty.
    """
    events = [e for e in evidences if not is_standing(e)]
    facts = [e for e in evidences if is_standing(e)]
    newest = max(e.timestamp for e in events or facts)
    recent = [e for e in events if newest - e.timestamp <= time_window]
    # As in split_incidents, settings do not change the time window.
    in_force = _facts_in_force(facts, newest + time_window)
    group = _as_group(evidences[0].entity_id, recent or in_force)
    if recent:
        group.evidences = in_force + group.evidences
    return group


def split_incidents(
    evidences: list[Evidence], time_window: timedelta = DEFAULT_TIME_WINDOW
) -> list[EvidenceGroup]:
    """Split evidence into one group per entity and time window.

    Settings such as antenna tilt are usually recorded long before a fault,
    so the values in force are added to every later group of that entity.
    They do not change the group's time window. An entity that has only
    such facts gets a single group.
    """
    by_entity: dict[str, list[Evidence]] = {}
    for evidence in evidences:
        by_entity.setdefault(evidence.entity_id, []).append(evidence)

    incidents: list[EvidenceGroup] = []
    for entity_id, items in by_entity.items():
        facts = [e for e in items if is_standing(e)]
        events = [e for e in items if not is_standing(e)]
        if not events:
            latest = max(e.timestamp for e in facts)
            incidents.append(_as_group(entity_id, _facts_in_force(facts, latest)))
            continue
        for group in correlate_by_entity(events, time_window)[entity_id]:
            # Allow for settings exported shortly after the event itself.
            moment = (group.window_end or events[0].timestamp) + time_window
            group.evidences = _facts_in_force(facts, moment) + group.evidences
            incidents.append(group)
    return incidents


def _as_group(entity_id: str, evidences: list[Evidence]) -> EvidenceGroup:
    """Create a group whose time window covers the given evidence."""
    group = EvidenceGroup(entity_id=entity_id)
    for evidence in evidences:
        group.add(evidence)
    return group


def merge_groups(groups: list[EvidenceGroup]) -> EvidenceGroup:
    """Merge multiple evidence groups (e.g. from related entities such as a
    serving cell and its neighbor cells) into a single correlated group."""
    if not groups:
        raise ValueError("cannot merge an empty list of evidence groups")
    merged = EvidenceGroup(entity_id=groups[0].entity_id)
    for group in groups:
        for evidence in group.evidences:
            merged.add(evidence)
    return merged


def find_cross_layer_groups(
    groups_by_entity: dict[str, list[EvidenceGroup]],
) -> dict[str, list[EvidenceGroup]]:
    """Filter correlated groups down to those exhibiting cross-layer
    evidence (more than one distinct ``EvidenceLayer``). These are the
    ambiguous cases, such as a radio KPI degradation whose real cause lies
    in the transport or core network."""
    filtered: dict[str, list[EvidenceGroup]] = {}
    for entity_id, groups in groups_by_entity.items():
        cross_layer_groups = [
            g for g in groups if len(g.covered_layers()) > 1
        ]
        if cross_layer_groups:
            filtered[entity_id] = cross_layer_groups
    return filtered

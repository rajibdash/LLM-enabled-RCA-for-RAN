# Author: Rajib Dash
"""Diagnose a continuous feed of records.

For each entity, only the most recent time window is kept, together with the
settings in force. A report is made when the diagnosis of an entity changes,
so a steady state does not repeat itself and memory use stays limited.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

from ran_rca.api.pipeline import diagnose, gap
from ran_rca.common.models import Evidence, EvidenceGroup, RCAResult
from ran_rca.correlation.correlator import DEFAULT_TIME_WINDOW, is_standing, latest_window
from ran_rca.correlation.topology import Connections, EntityFacts, collect_facts
from ran_rca.ingestion.fields import warn_about_fields
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.validation.validator import ScoringSettings

logger = logging.getLogger(__name__)

#: Wait this long without new records before diagnosing, because the
#: evidence of one incident arrives in several records.
SETTLE_SECONDS = 1.0
#: Diagnose at least this often while records keep arriving.
MAX_WAIT_SECONDS = 5.0
#: Entities that send nothing for this long are removed.
FORGET_AFTER = timedelta(days=1)
#: Later times than this must be wrong. Less would reject local times that
#: are read as UTC, because their zone is missing.
MAX_AHEAD = timedelta(days=1)


class LiveMonitor:
    """Keeps the recent evidence of each entity and reports changes."""

    def __init__(
        self,
        incident_id: str = "incident-live",
        engine: ReasoningEngine | None = None,
        scoring: ScoringSettings | None = None,
        time_window: timedelta = DEFAULT_TIME_WINDOW,
        forget_after: timedelta = FORGET_AFTER,
    ) -> None:
        """Create a monitor. An entity is removed when nothing arrives for
        ``forget_after``. The other arguments are as for ``run_incidents``."""
        self.incident_id = incident_id
        self.engine = engine or ReasoningEngine()
        self.scoring = scoring
        self.time_window = time_window
        self.forget_after = forget_after
        self._evidence: dict[str, list[Evidence]] = {}
        #: When each entity last sent a record, on this computer's clock.
        self._arrived: dict[str, float] = {}
        self._groups: dict[str, EvidenceGroup] = {}
        self._facts: dict[str, EntityFacts] = {}
        #: Causes last reported for each entity, with their verified flag.
        self._causes: dict[str, set[tuple[str, bool]]] = {}
        #: Sudden changes in the last diagnosis: the value and its direction.
        self._jumps: dict[str, set[tuple[str, bool]]] = {}
        #: Fields already reported as unknown or not believable.
        self._odd_fields: set[str] = set()
        self._changed: dict[str, None] = {}  # A dict keeps the order of arrival.

    def add(self, record: dict[str, Any]) -> None:
        """Take in one raw record. Unusable or late records are logged and
        ignored."""
        for evidence in normalize_records([record]):
            entity = str(evidence.entity_id)
            if evidence.timestamp > datetime.now(UTC) + MAX_AHEAD:
                # It would make all correct records look too old.
                logger.warning(
                    "Ignoring a record for %s with a time in the future: %s", entity, evidence.timestamp
                )
                continue
            group = self._groups.get(entity)
            newest = group.window_end if group else None
            if newest and not is_standing(evidence) and newest - evidence.timestamp > self.time_window:
                logger.warning("Ignoring a record for %s that is older than the time window", entity)
                continue
            self._evidence.setdefault(entity, []).append(evidence)
            self._arrived[entity] = time.monotonic()
            self._changed[entity] = None

    def update(self) -> list[RCAResult]:
        """Diagnose the entities with new records and return those whose
        causes changed or that show a new sudden change. A cause that has gone
        is reported once as ``M0``."""
        self._forget_silent()
        reports = []
        changed, self._changed = list(self._changed), {}
        for entity in changed:
            group = latest_window(self._evidence[entity], self.time_window)
            # Dropping the rest here is what limits memory use.
            self._evidence[entity] = list(group.evidences)
            self._groups[entity] = group
            warn_about_fields(group.evidences, self._odd_fields)
            self._facts[entity] = collect_facts(group)
            result = diagnose(group, f"{self.incident_id}/{entity}", self.engine, self.scoring)
            causes = {(h.code, h.verified) for h in result.ranked_hypotheses if h.code != "M0"}
            # Not the time, which can shift slightly as records arrive.
            jumps = {(c.attribute, c.after > c.before) for c in result.changes}
            if causes != self._causes.get(entity, set()) or jumps - self._jumps.get(entity, set()):
                reports.append((entity, result))
            self._causes[entity], self._jumps[entity] = causes, jumps
        # Look for related entities once all of them are up to date.
        connections = Connections(self._facts) if reports else None
        for entity, result in reports:
            result.related_reasons = self._related(entity, connections) if connections else {}
            result.related_incidents = list(result.related_reasons)
        return [result for _, result in reports]

    def _forget_silent(self) -> None:
        """Remove entities that no longer send, which also limits memory use."""
        limit = time.monotonic() - self.forget_after.total_seconds()
        for entity in [name for name, arrived in self._arrived.items() if arrived < limit]:
            logger.info("Removing %s, which has stopped sending", entity)
            stores: tuple[dict[str, Any], ...] = (
                self._evidence, self._groups, self._facts, self._causes, self._jumps, self._arrived,
                self._changed,
            )
            for store in stores:
                store.pop(entity, None)

    def _related(self, entity: str, connections: Connections) -> dict[str, str]:
        """Name connected entities that have a cause at about the same time,
        each with the reason why it is connected."""
        return {
            f"{self.incident_id}/{other}": reason
            for other, reason in connections.of(entity).items()
            if self._causes.get(other) and gap(self._groups[entity], self._groups[other]) <= self.time_window
        }


def _parse(line: str) -> dict[str, Any] | None:
    """Read one JSON record. A bad line is logged and skipped, because one
    faulty message must not stop the feed."""
    if not line.strip():
        return None
    try:
        record = json.loads(line)
    except ValueError as exc:
        logger.warning("Skipping a line that is not valid JSON: %s", exc)
        return None
    if not isinstance(record, dict):
        logger.warning("Skipping a line that is not a record")
        return None
    return record


def follow(
    lines: Iterable[str],
    monitor: LiveMonitor,
    settle: float = SETTLE_SECONDS,
    max_wait: float = MAX_WAIT_SECONDS,
) -> Iterator[RCAResult]:
    """Read JSON Lines until they end and yield each changed diagnosis.

    Records are diagnosed when none has arrived for ``settle`` seconds, and
    at the latest ``max_wait`` seconds after the first one that is waiting.
    """
    # Reading blocks, so it runs in its own thread. The size limit makes a
    # fast sender wait instead of filling the memory. None marks the end.
    received: queue.Queue[str | None] = queue.Queue(maxsize=10_000)

    def read() -> None:
        """Pass lines on until the input ends or fails."""
        try:
            for line in lines:
                received.put(line)
        except (OSError, ValueError) as exc:
            logger.warning("The input ended with an error: %s", exc)
        finally:
            received.put(None)

    threading.Thread(target=read, daemon=True).start()

    deadline: float | None = None
    while True:
        try:
            if deadline is None:
                line = received.get()
            else:
                line = received.get(timeout=max(0.0, min(settle, deadline - time.monotonic())))
        except queue.Empty:
            deadline = None
            yield from monitor.update()
            continue
        if line is None:
            yield from monitor.update()
            return
        if (record := _parse(line)) is not None:
            monitor.add(record)
            deadline = deadline or time.monotonic() + max_wait
        if deadline is not None and time.monotonic() >= deadline:
            deadline = None
            yield from monitor.update()

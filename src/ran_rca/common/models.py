# Author: Rajib Dash
"""Shared data models for telecom evidence and RCA hypotheses.

These lightweight dataclasses implement the "canonical evidence
representation" described in the paper's design (Section 7.1 / 4.1 of
docs/paper/AI-ML-or-LLM-RCA.md): heterogeneous telemetry is normalized into a common
structure before any reasoning takes place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class EvidenceLayer(StrEnum):
    """Network layer / domain associated with a piece of evidence."""

    PHYSICAL = "physical"
    MAC_RLC = "mac_rlc"
    RRC = "rrc"
    TRANSPORT = "transport"
    CORE = "core"
    CONFIGURATION = "configuration"
    SERVICE = "service"
    UNKNOWN = "unknown"


class EvidenceType(StrEnum):
    """Kind of telemetry source the evidence originated from."""

    ALARM = "alarm"
    KPI = "kpi"
    LOG = "log"
    TOPOLOGY = "topology"
    CONFIGURATION = "configuration"
    TICKET = "ticket"
    ENGINEERING_PARAMETER = "engineering_parameter"
    UNKNOWN = "unknown"


@dataclass
class Evidence:
    """A single, normalized piece of telecom evidence.

    Attributes:
        source: Where the evidence came from, e.g. ``"gnb_alarm_feed"``.
        evidence_type: The kind of evidence (alarm, KPI, log, ...).
        layer: The main network layer/domain this evidence relates to.
        entity_id: Identifier of the affected network entity (cell, site,
            gNodeB, service, etc.).
        timestamp: When the evidence was observed.
        attributes: Arbitrary key/value telemetry payload, e.g.
            ``{"downlink_throughput_mbps": 420.88}``.
        description: Optional human-readable description (e.g. alarm text,
            ticket note).
        other_layers: Further layers the same record covers. A drive-test
            row, for example, can hold radio, scheduling and handover data.
    """

    source: str
    evidence_type: EvidenceType
    entity_id: str
    timestamp: datetime
    attributes: dict[str, Any] = field(default_factory=dict)
    layer: EvidenceLayer = EvidenceLayer.UNKNOWN
    description: str = ""
    other_layers: tuple[EvidenceLayer, ...] = ()

    @property
    def layers(self) -> tuple[EvidenceLayer, ...]:
        """Every layer this evidence covers, main layer first."""
        return (self.layer, *self.other_layers)

    def get(self, key: str, default: Any = None) -> Any:
        """Convenience accessor into ``attributes``."""
        return self.attributes.get(key, default)


@dataclass
class EvidenceGroup:
    """A set of correlated evidence sharing a time window / entity scope."""

    entity_id: str
    evidences: list[Evidence] = field(default_factory=list)
    window_start: datetime | None = None
    window_end: datetime | None = None

    def add(self, evidence: Evidence) -> None:
        """Add an item and widen the time window to include it."""
        self.evidences.append(evidence)
        if self.window_start is None or evidence.timestamp < self.window_start:
            self.window_start = evidence.timestamp
        if self.window_end is None or evidence.timestamp > self.window_end:
            self.window_end = evidence.timestamp

    def by_layer(self, layer: EvidenceLayer) -> list[Evidence]:
        """Return the evidence that covers one network layer."""
        return [e for e in self.evidences if layer in e.layers]

    def covered_layers(self) -> set[EvidenceLayer]:
        """Return every network layer that the evidence covers."""
        return {layer for e in self.evidences for layer in e.layers}

    def by_type(self, evidence_type: EvidenceType) -> list[Evidence]:
        """Return the evidence of one kind, such as alarms or KPIs."""
        return [e for e in self.evidences if e.evidence_type == evidence_type]


@dataclass
class RootCauseHypothesis:
    """A candidate root cause with its score, evidence and check results.

    The score and the ``verified`` flag are this project's additions; the
    paper does not define them.
    """

    code: str
    description: str
    layer: EvidenceLayer = EvidenceLayer.UNKNOWN
    score: float = 0.0
    supporting_evidence: list[str] = field(default_factory=list)
    contradicting_evidence: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    verified: bool = False
    #: Passages from the user's own documents that relate to this cause.
    references: list[str] = field(default_factory=list)
    #: True if a language model chose this cause. Only breaks ties in ranking.
    preferred: bool = False
    #: The language model's reason. Kept apart from the evidence, because it
    #: may not be true.
    model_reason: str = ""
    #: What the reason says that fits the data, and what does not.
    model_facts_confirmed: list[str] = field(default_factory=list)
    model_facts_wrong: list[str] = field(default_factory=list)
    #: Name of the check that found this cause; empty if none did.
    check: str = ""
    #: When the cause was present, if not during the whole incident.
    periods: list[tuple[datetime, datetime]] = field(default_factory=list)

    def _describe_facts(self) -> str:
        """Say how well the language model's reason fits the data."""
        parts = []
        if self.model_facts_confirmed:
            parts.append(f"found in the data: {'; '.join(self.model_facts_confirmed)}")
        if self.model_facts_wrong:
            parts.append(f"WRONG: {'; '.join(self.model_facts_wrong)}")
        return ". ".join(parts) or "none cited, so it could not be checked"

    def explain(self, with_checks: bool = True) -> str:
        """Produce a short, explainable-output style summary.

        ``with_checks=False`` leaves out the list of all checks, for reports
        that already show it.
        """
        lines = [f"Root cause candidate {self.code}: {self.description}"]
        if self.check:
            lines.append(f"Found by: {self.check}")
        if self.periods:
            shown = [f"{start.isoformat()} to {end.isoformat()}" for start, end in self.periods[:3]]
            more = f"; and {len(self.periods) - 3} more" if len(self.periods) > 3 else ""
            lines.append(f"Only during: {'; '.join(shown)}{more}")
        if self.checks and with_checks:
            checks_str = ", ".join(f"{k}={v}" for k, v in self.checks.items())
            lines.append(f"Diagnostic checks: {checks_str}")
        if self.supporting_evidence:
            lines.append("Supporting evidence: " + "; ".join(self.supporting_evidence))
        if self.references:
            lines.append("Related documents: " + "; ".join(self.references))
        if self.model_reason:
            lines.append(f"Language model's reason: {self.model_reason}")
            lines.append(f"Values in this reason: {self._describe_facts()}")
        if self.contradicting_evidence:
            lines.append(
                "Contradicting evidence: " + "; ".join(self.contradicting_evidence)
            )
        lines.append(f"Confidence score: {self.score:.3f} (verified={self.verified})")
        return "\n".join(lines)


@dataclass
class SuddenChange:
    """A value that jumped from one level to another within an incident."""

    entity_id: str
    attribute: str
    timestamp: datetime
    before: float
    after: float

    def describe(self) -> str:
        """Return the change as readable text."""
        verb = "rose" if self.after > self.before else "fell"
        levels = f"from {self.before:.4g} to {self.after:.4g}"
        return f"{self.attribute} of {self.entity_id} {verb} {levels} at {self.timestamp.isoformat()}"


@dataclass
class StandardAlarm:
    """An alarm from the O-RAN or 3GPP lists."""

    entity_id: str
    label: str
    timestamp: datetime
    #: As reported, or the severities that the O-RAN list allows.
    severity: str = ""
    source: str = ""
    cleared: bool = False
    #: The check it supports; empty if it is only listed.
    check: str = ""
    #: Where to look first.
    reasons: str = ""

    def describe(self) -> str:
        """Return the alarm as readable text."""
        details = ", ".join(filter(None, (self.severity, "ended" if self.cleared else "")))
        text = f"{self.label}" + (f" ({details})" if details else "")
        text += f" on {self.entity_id}" + (f", {self.source}" if self.source else "")
        text += f" at {self.timestamp.isoformat()}"
        return text + (f". Possible reasons: {self.reasons}" if self.reasons and not self.cleared else "")


@dataclass
class RCAResult:
    """Final, ranked output of the RCA pipeline for a given incident."""

    incident_id: str
    ranked_hypotheses: list[RootCauseHypothesis] = field(default_factory=list)
    symptom: str = ""
    entities: list[str] = field(default_factory=list)
    window_start: datetime | None = None
    window_end: datetime | None = None
    #: Names of incidents in connected entities at about the same time.
    related_incidents: list[str] = field(default_factory=list)
    #: Why each of them is related, such as "same site".
    related_reasons: dict[str, str] = field(default_factory=dict)
    #: Sudden changes. They show that something happened, not why.
    changes: list[SuddenChange] = field(default_factory=list)
    #: Alarms from the O-RAN and 3GPP lists, whether or not they explain the problem.
    alarms: list[StandardAlarm] = field(default_factory=list)
    #: Checks that could not be judged, because their data is missing.
    checks_without_data: list[str] = field(default_factory=list)

    @property
    def top_hypothesis(self) -> RootCauseHypothesis | None:
        """The highest-ranked candidate, or ``None`` if there are none."""
        return self.ranked_hypotheses[0] if self.ranked_hypotheses else None

    def check_results(self) -> dict[str, bool]:
        """Return every check with its result. One that fired only during a
        part of the incident counts as fired."""
        results: dict[str, bool] = {}
        for hypothesis in self.ranked_hypotheses:
            for name, fired in hypothesis.checks.items():
                results[name] = results.get(name, False) or fired
        return results

    def explain(self) -> str:
        """Return the full report as readable text, best candidate first."""
        if not self.ranked_hypotheses:
            return f"Incident {self.incident_id}: no root cause candidates found."
        lines = [f"Incident {self.incident_id} — Root Cause Analysis"]
        if self.entities:
            lines.append(f"Affected: {', '.join(self.entities)}")
        if self.window_start and self.window_end:
            lines.append(f"Period: {self.window_start.isoformat()} to {self.window_end.isoformat()}")
        if self.symptom:
            lines.append(f"Symptom: {self.symptom}")
        if self.related_incidents:
            reasons = self.related_reasons
            names = [f"{name} ({reasons.get(name, 'connected')})" for name in self.related_incidents]
            lines.append(f"Related incidents: {', '.join(names)}")
        lines += [f"Alarm: {alarm.describe()}" for alarm in self.alarms]
        lines += [f"Sudden change: {change.describe()}" for change in self.changes]
        # Every candidate comes from the same checks, so they are listed once.
        checks = self.check_results()
        missing = [name for name in self.checks_without_data if checks.get(name) is False]
        for title, wanted in (("Checks that fired", True), ("Checks that did not fire", False)):
            names = [name for name, fired in checks.items() if fired is wanted and name not in missing]
            if checks:
                lines.append(f"{title}: {', '.join(names) or 'none'}")
        if missing:
            lines.append(f"Checks without data: {', '.join(missing)}")
        for rank, hyp in enumerate(self.ranked_hypotheses, start=1):
            lines.append(f"\n#{rank} (score={hyp.score:.3f})")
            lines.append(hyp.explain(with_checks=False))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return the result as plain data that can be written as JSON."""
        return {
            "incident_id": self.incident_id,
            "entities": self.entities,
            "window_start": self.window_start.isoformat() if self.window_start else None,
            "window_end": self.window_end.isoformat() if self.window_end else None,
            "symptom": self.symptom,
            "related_incidents": self.related_incidents,
            "related_reasons": self.related_reasons,
            "alarms": [
                {
                    "entity_id": alarm.entity_id,
                    "alarm": alarm.label,
                    "timestamp": alarm.timestamp.isoformat(),
                    "severity": alarm.severity,
                    "source": alarm.source,
                    "cleared": alarm.cleared,
                    "possible_reasons": alarm.reasons,
                }
                for alarm in self.alarms
            ],
            "changes": [
                {
                    "entity_id": change.entity_id,
                    "attribute": change.attribute,
                    "timestamp": change.timestamp.isoformat(),
                    "before": change.before,
                    "after": change.after,
                }
                for change in self.changes
            ],
            "checks_without_data": self.checks_without_data,
            "hypotheses": [
                {
                    "code": hyp.code,
                    "description": hyp.description,
                    "layer": hyp.layer.value,
                    "score": round(hyp.score, 3),
                    "verified": hyp.verified,
                    "periods": [[start.isoformat(), end.isoformat()] for start, end in hyp.periods],
                    "checks": hyp.checks,
                    "supporting_evidence": hyp.supporting_evidence,
                    "contradicting_evidence": hyp.contradicting_evidence,
                    "references": hyp.references,
                    "model_reason": hyp.model_reason,
                    "model_facts_confirmed": hyp.model_facts_confirmed,
                    "model_facts_wrong": hyp.model_facts_wrong,
                }
                for hyp in self.ranked_hypotheses
            ],
        }

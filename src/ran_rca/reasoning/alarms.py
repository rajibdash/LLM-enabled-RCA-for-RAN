# Author: Rajib Dash
"""Recognize standard alarms in the evidence.

A record names its alarm with ``oran_fault_id`` (O-RAN WG4) or
``probable_cause`` (3GPP, as a number or name). The equipment has measured
these states itself, so an alarm supports a cause like any other check.
"""
from __future__ import annotations

import re
from typing import Any

from ran_rca.common.models import Evidence, EvidenceGroup, StandardAlarm
from ran_rca.reasoning.alarm_lists import ORAN_FAULTS, PROBABLE_CAUSES

#: With these severities, the unit still works.
_HARMLESS = frozenset({"minor", "warning"})
#: O-RAN leaves these numbers to the vendors.
_VENDOR_IDS = range(1000, 65536)


def _plain(name: str) -> str:
    """Ignore spaces, case and punctuation: LossOfSignal, "Loss of signal"."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _names() -> dict[str, tuple[int, str, str]]:
    """Index the probable causes by number, name and abbreviation."""
    index: dict[str, tuple[int, str, str]] = {}
    for item in PROBABLE_CAUSES:
        name, _, short = item[1].partition("(")
        for key in (str(item[0]), _plain(name), _plain(short)):
            if key:
                index.setdefault(key, item)
    return index


_CAUSES = _names()


def _as_id(value: Any) -> int | None:
    """Read an identifier that can also be stored as text or as 5.0."""
    try:
        number = float(value)
        return int(number) if number.is_integer() and not isinstance(value, bool) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _look_up(evidence: Evidence) -> tuple[str, str, str, str] | None:
    """Return the label, default severity, check and possible reasons."""
    if (fault := evidence.get("oran_fault_id")) is not None:
        number = _as_id(fault)
        if number in ORAN_FAULTS:
            known = ORAN_FAULTS[number]
            return f"O-RAN {number} {known.name}", known.severity, known.check, known.reasons
        kind = "vendor-specific" if number in _VENDOR_IDS else "unknown"
        return f"O-RAN {fault} ({kind})", "", "", ""
    if (cause := evidence.get("probable_cause")) is not None:
        number = _as_id(cause)
        item = _CAUSES.get(str(number) if number is not None else _plain(str(cause)))
        return (f"3GPP {item[0]} {item[1]}", "", item[2], "") if item else (f"{cause} (unknown)", "", "", "")
    return None


def find_alarms(group: EvidenceGroup) -> list[StandardAlarm]:
    """Return each standard alarm once, in order of time.

    An alarm supports a cause unless it is a notice that the alarm has ended,
    or its severity says that the unit still works.
    """
    alarms: dict[tuple[str, ...], StandardAlarm] = {}
    for evidence in sorted(group.evidences, key=lambda e: e.timestamp):
        found = _look_up(evidence)
        if found is None:
            continue
        label, usual, check, reasons = found
        severity = str(evidence.get("alarm_severity") or usual).strip().lower()
        cleared = str(evidence.get("alarm_cleared")).strip().lower() == "true" or severity == "cleared"
        source = str(evidence.get("alarm_source") or "")
        key = (str(evidence.entity_id), label, source, severity, str(cleared))
        if key not in alarms:
            supports = "" if cleared or severity in _HARMLESS else check
            alarms[key] = StandardAlarm(
                key[0], label, evidence.timestamp, severity, source, cleared, supports, reasons
            )
    return list(alarms.values())

# Author: Rajib Dash
"""Read usable values from evidence, ignoring badly formatted ones."""
from __future__ import annotations

import logging
import math
from typing import Any

from ran_rca.common.models import EvidenceGroup

logger = logging.getLogger(__name__)


def numeric_values(group: EvidenceGroup, key: str) -> list[float]:
    """Collect the usable numeric values of one attribute across a group.

    Numbers stored as text (e.g. ``"90"``) are converted. Values that are
    not finite numbers are skipped with a warning, so one bad reading does
    not stop the diagnosis.
    """
    values: list[float] = []
    for evidence in group.evidences:
        raw = evidence.get(key)
        if raw is None:
            continue
        try:
            # float(True) is 1.0, so booleans must be refused explicitly.
            if isinstance(raw, bool):
                raise TypeError("boolean is not a measurement")
            number = float(raw)
            if not math.isfinite(number):
                raise ValueError("value is not finite")
        except (TypeError, ValueError, OverflowError) as exc:
            logger.warning(
                "Ignoring non-numeric %s=%r for entity %s (%s)",
                key, raw, evidence.entity_id, exc,
            )
            continue
        values.append(number)
    return values


def truth_values(group: EvidenceGroup, key: str) -> list[bool]:
    """Collect the true/false values of one attribute, also as text."""
    values: list[bool] = []
    for evidence in group.evidences:
        raw: Any = evidence.get(key)
        if raw is None:
            continue
        text = str(raw).strip().lower()
        if text in ("true", "false"):
            values.append(text == "true")
        else:
            logger.warning("Ignoring %s=%r for entity %s: not true or false", key, raw, evidence.entity_id)
    return values

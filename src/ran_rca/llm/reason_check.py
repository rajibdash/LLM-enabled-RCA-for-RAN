# Author: Rajib Dash
"""Compare what a language model says with the data it was given.

A model can write a convincing reason with values that do not exist. Three
things are checked: the values it cites, the other numbers in its text, and
the faults it names. This shows that a reason fits the data, not that the
conclusion drawn from it is right.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from statistics import mean
from typing import Any

from ran_rca.common.models import EvidenceGroup
from ran_rca.common.numbers import to_number
from ran_rca.reasoning.causes import CHECK_TO_CAUSE, same_fault
from ran_rca.reasoning.text_hints import find_text_hints

#: A number that is not part of a name (R7, 5G, cell-1), a date, a time or
#: the rule "PCI mod 30".
_NUMBER = re.compile(r"(?<![\w.,:-])(?<!mod )-?\d+(?:[.,]\d+)?(?![\d:]|-\d|G\b|GPP)")

#: More items than this are not read from one reply.
_MAX_FACTS = 10


@dataclass
class ReasonCheck:
    """Which statements of a model fit the data."""

    confirmed: list[str] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)

    @property
    def trusted(self) -> bool:
        """True if something was confirmed and nothing was wrong."""
        return bool(self.confirmed) and not self.wrong


def read_facts(items: Any) -> list[tuple[str, Any]]:
    """Read ``[{"field": ..., "value": ...}]`` from a reply, skipping
    anything that has another form."""
    facts = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("field"), str) and item.get("value") is not None:
            facts.append((item["field"].strip(), item["value"]))
    return facts[:_MAX_FACTS]


def _numbers(value: Any) -> list[float]:
    """Return the numbers in a value, which can be a list or have a unit."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers(item)]
    try:
        return [to_number(value)]
    except (TypeError, ValueError, OverflowError):
        return [to_number(text) for text in _NUMBER.findall(str(value)) if not _is_ambiguous(text)]


def _is_ambiguous(text: str) -> bool:
    """True for a number such as 1,234, which can be read in two ways."""
    try:
        to_number(text)
    except ValueError:
        return True
    return False


def _close(stated: float, actual: float) -> bool:
    """True if one number is the other, possibly rounded.

    The last digit that is given may be rounded: 62 fits 62.4, but 62.0 and
    62 cannot be told apart, so both count as whole numbers.
    """
    digits = len(repr(stated).partition(".")[2].rstrip("0"))
    return abs(stated - actual) <= 0.5 * 10**-digits + 1e-9


def _known(numbers: list[float]) -> list[float]:
    """Return the values a statement may refer to: each one, and the average."""
    return [*numbers, mean(numbers)] if numbers else []


def _recorded(group: EvidenceGroup, name: str) -> list[Any]:
    """Return every value of one field, with lists taken apart."""
    values: list[Any] = []
    for evidence in group.evidences:
        raw = evidence.get(name)
        values += raw if isinstance(raw, (list, tuple)) else [] if raw is None else [raw]
    return values


def _in_text(group: EvidenceGroup, quote: str) -> bool:
    """True if an alarm, log or ticket contains these words."""
    words = " ".join(quote.casefold().split()).strip("\"'. ")
    texts = (" ".join(str(e.description or "").casefold().split()) for e in group.evidences)
    return len(words) >= 4 and any(words in text for text in texts)


def _check_fact(group: EvidenceGroup, name: str, value: Any) -> str:
    """Return an empty string if the data has this value, or what is wrong."""
    key = "_".join(name.casefold().split())
    if key == "description":
        return "" if _in_text(group, str(value)) else "no such text"
    recorded = _recorded(group, key)
    if not recorded:
        return "not in the data"
    actual = _numbers(recorded)
    if actual:
        stated = _numbers(value)
        if stated and all(any(_close(number, real) for real in _known(actual)) for number in stated):
            return ""
    elif str(value).strip().casefold() in {str(item).strip().casefold() for item in recorded}:
        return ""
    shown = ", ".join(str(item) for item in recorded[:3]) + (", ..." if len(recorded) > 3 else "")
    return f"the data has {shown}"


def check_facts(group: EvidenceGroup, facts: list[tuple[str, Any]]) -> ReasonCheck:
    """Compare cited values with the data."""
    result = ReasonCheck()
    for name, value in facts:
        # One line and a limited length, so it cannot imitate the report.
        text = " ".join(f"{name}={value}".split())[:100]
        problem = _check_fact(group, name, value)
        target = result.wrong if problem else result.confirmed
        target.append(f"{text} ({problem})" if problem else text)
    return result


def check_reason(
    group: EvidenceGroup,
    checks: Mapping[str, bool],
    code: str,
    reason: str,
    facts: list[tuple[str, Any]],
    knowledge: str = "",
) -> ReasonCheck:
    """Compare a reason and its cited values with the data.

    ``code`` is the cause the model chose. Whether a check supports that one
    is judged elsewhere, so naming it, or another side of the same fault, is not
    counted as a mistake here. ``knowledge`` is what the model was told besides
    the evidence. It may contain limits, such as 1 km, that a reason can use.
    """
    result = check_facts(group, facts)
    everything = [
        number
        for evidence in group.evidences
        for numbers in ([*map(_numbers, evidence.attributes.values()), _numbers(evidence.description or "")])
        for number in numbers
    ]
    names = {name for evidence in group.evidences for name in evidence.attributes}
    averages = [average for name in names if (n := _numbers(_recorded(group, name))) for average in [mean(n)]]
    cited = [number for _, value in facts for number in _numbers(value)]
    for text in dict.fromkeys(_NUMBER.findall(reason)):
        if _is_ambiguous(text):
            continue
        number = to_number(text)
        # A wrong cited value has been reported already.
        if not any(_close(number, real) for real in [*everything, *averages, *cited, *_numbers([knowledge])]):
            result.wrong.append(f"the number {text} is not in the data")

    # The same search as for tickets finds the faults named in the reason. It
    # understands denials, so "no ping-pong" is not taken as a claim.
    chosen = next((name for name, cause in CHECK_TO_CAUSE.items() if cause[0] == code), "")
    if group.evidences:
        spoken = replace(group.evidences[0], description=reason, attributes={})
        for name in find_text_hints(replace(group, evidences=[spoken])):
            cause, meaning, *_ = CHECK_TO_CAUSE[name]
            if not same_fault(chosen, [name]) and not checks.get(name):
                result.wrong.append(f"no check supports {cause}: {meaning}")
    return result

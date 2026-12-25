# Author: Rajib Dash
"""Find mentions of known causes in alarm, log and ticket text.

This is simple phrase matching, not language understanding. A mention shows
where to look; it is never treated as a measurement.
"""
from __future__ import annotations

import re

from ran_rca.common.models import EvidenceGroup

#: Phrases that point to the cause behind each diagnostic check.
_PHRASES = {
    "speed_check": r"high[- ]speed (?:train|rail|user|ue|vehicle)|fast[- ]moving",
    "low_rb_check": r"(?:prb|rb|resource block)s? (?:shortage|exhaustion|congestion)|cell congestion",
    "handover_check": r"ping[- ]?pong|(?:frequent|repeated|excessive|too many) (?:handover|ho)s?\b",
    "distance_check": r"over[- ]?shoot(?:s|ing)?|over[- ]?reach(?:es|ing)?",
    "downtilt_check": r"(?:excessive|aggressive|wrong|incorrect) (?:down)?tilt"
    r"|tilt (?:is )?too (?:large|high|steep)",
    "interference_check": r"pci (?:mod(?:ulo)?[- ]?\d* )?(?:collision|conflict|confusion)",
    "transport_check": r"(?:backhaul|fronthaul|midhaul|transport|microwave)(?: link)? "
    r"(?:is )?(?:congestion|congested|down|failure|fault|degraded|degradation)",
}
_PATTERNS = {name: re.compile(rf"\b(?:{text})", re.IGNORECASE) for name, text in _PHRASES.items()}

#: A denial shortly before the phrase, such as "no sign of PCI collision".
_DENIAL = re.compile(r"\b(?:no|not|without|never|ruled out)\b[^.;,]{0,40}$", re.IGNORECASE)


def find_text_hints(group: EvidenceGroup) -> dict[str, str]:
    """Return, for each check whose cause is mentioned, a note quoting the
    first mention that is not denied."""
    hints: dict[str, str] = {}
    for evidence in group.evidences:
        text = " ".join(str(evidence.description or "").split())
        for name, pattern in _PATTERNS.items():
            if name in hints:
                continue
            for match in pattern.finditer(text):
                if not _DENIAL.search(text[: match.start()]):
                    kind = evidence.evidence_type.value
                    hints[name] = f'Mentioned in {kind} text: "{match.group()}"'
                    break
    return hints

# Author: Rajib Dash
"""Find mentions of known causes in alarm, log and ticket text.

This is phrase matching, not language understanding. A mention shows where
to look; it is never treated as a measurement. Phrases in other wording or
languages can be added in the settings file.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Protocol

from ran_rca.common.models import EvidenceGroup
from ran_rca.reasoning.causes import CHECK_TO_CAUSE

#: Up to five words between the parts of a phrase, in the same sentence:
#: "backhaul link to hub is congested".
_GAP = r"(?:[ -]\w+){0,5}?[ -]"

#: Phrases that point to the cause behind each diagnostic check.
_PHRASES = {
    "speed_check": r"high[- ]speed (?:train|rail|user|ue|vehicle)|fast[- ]moving",
    "low_rb_check": r"(?:prb|rb|resource block)s? (?:shortage|exhaustion|exhausted|congestion)"
    rf"|cell (?:congestion|overload)|cell{_GAP}(?:congested|overloaded)",
    "handover_check": r"ping[- ]?pong|(?:frequent|repeated|excessive|too many) (?:handover|ho)s?\b"
    rf"|(?:switching|bouncing|jumping|toggling){_GAP}between{_GAP}?(?:cells|sectors)",
    "distance_check": r"over[- ]?shoot(?:s|ing)?|over[- ]?reach(?:es|ing)?",
    "downtilt_check": r"(?:excessive|aggressive|wrong|incorrect) (?:down)?tilt"
    rf"|(?:down)?tilt(?:ed)?{_GAP}?too (?:large|high|steep|low|far down)",
    "interference_check": r"pci (?:mod(?:ulo)?[- ]?\d* )?(?:collision|conflict|clash)",
    "neighbor_check": rf"neighbou?r(?:ing)? cell{_GAP}(?:better|stronger|faster)",
    "sinr_check": r"(?:low|poor|bad) sinr",
    "bler_check": r"(?:high|excessive) (?:bler|block error rate)",
    "rank_check": r"(?:low|poor) (?:mimo )?rank|rank[ -](?:1|one) only",
    "vswr_check": r"(?:high|excessive) vswr|vswr (?:alarm|too high|over threshold)",
    "rlf_check": r"radio link failures?|rlfs?",
    "coverage_check": r"coverage holes?|(?:no|weak|poor|bad) coverage",
    "uplink_noise_check": r"(?:uplink|external|high|strong) interference",
    "sync_check": r"(?:gps|gnss|clock|sync(?:hroni[sz]ation)?)(?: \w+)? (?:lost|loss|failure|alarm)",
    "handover_failure_check": r"handover failures?|failed handovers?",
    "neighbor_list_check": r"missing neighbou?rs?",
    "branch_check": r"antenna branch (?:failure|failed|fault)|branch imbalance",
    "traffic_check": r"sleeping cell",
    "beam_check": r"beam failures?",
    "pci_confusion_check": r"duplicate pcis?|pci confusion",
    "overlap_check": r"pilot pollution|no dominant cell",
    "hardware_check": r"(?:hardware|radio unit|amplifier|baseband(?: unit)?) (?:fault|failure|failed)",
    "temperature_check": r"over[- ]?heat(?:ing|ed)?|high temperature|fan (?:failure|failed|fault)",
    "power_check": r"mains (?:failure|failed|lost)|power (?:outage|failure)|(?:running )?on battery",
    "software_check": r"software (?:crash|crashed|bug|fault)|(?:failed upgrade|upgrade failed)",
    "microwave_check": r"rain fad(?:e|ing)|microwave fad(?:e|ing)",
    "pim_check": r"passive intermodulation|pim",
    "external_check": r"jammers?|jamming|illegal (?:repeater|transmitter)s?",
    "ducting_check": r"(?:atmospheric |tropospheric )?ducting",
    "blocked_path_check": r"(?:signal|antenna|line of sight) (?:is )?(?:blocked|obstructed)",
    "anchor_signal_check": r"(?:weak|poor|bad) (?:4g|lte) (?:anchor|signal|coverage)",
    "anchor_load_check": rf"(?:4g|lte) anchor{_GAP}(?:congested|overloaded)",
    "nr_addition_check": r"(?:sgnb|scg|en-?dc|5g|nr) (?:addition|setup) (?:failures?|failed)|scg failures?",
    "transport_check": rf"(?:backhaul|fronthaul|midhaul|transport|microwave){_GAP}"
    r"(?:congestion|congested|down|failure|failed|fault|degraded|degradation|outage|saturated|overloaded"
    r"|packet loss)",
}
_PATTERNS = {name: re.compile(rf"\b(?:{text})\b", re.IGNORECASE) for name, text in _PHRASES.items()}

#: A denial shortly before the phrase, such as "no sign of PCI collision".
_DENIED_BEFORE = re.compile(r"\b(?:no|not|without|never|ruled out)\b[^.;,]{0,40}$", re.IGNORECASE)
#: A denial inside it, such as "backhaul is not congested".
_DENIED_INSIDE = re.compile(r"\b(?:no|not|never)\b|n't\b", re.IGNORECASE)
#: A denial shortly after it, such as "ping-pong was not seen". "Not ruled
#: out" and "not resolved" do not deny the problem.
_DENIED_AFTER = re.compile(
    r"^[^.;,]{0,30}?(?:(?:\b(?:not|never)|n't) (?:been |a |an |the )?"
    r"(?:seen|observed|found|detected|present|confirmed|cause|issue|problem)\b"
    r"|(?<!not )(?<!not been )(?<!not be )\b(?:ruled out|excluded)\b)",
    re.IGNORECASE,
)


def compile_phrases(phrases: Mapping[str, Sequence[str]]) -> dict[str, re.Pattern[str]]:
    """Turn extra phrases per cause code into patterns per check name.

    Phrases are matched as whole words, ignoring case. Raises ``ValueError``
    for an unknown cause code or an empty phrase.
    """
    checks = {cause[0]: name for name, cause in CHECK_TO_CAUSE.items()}
    patterns = {}
    for code, items in phrases.items():
        if code not in checks:
            raise ValueError(f"unknown cause code {code!r}")
        words = [" ".join(item.split()) for item in items]
        if not words or not all(words):
            raise ValueError(f"empty phrase for {code}")
        # Lookarounds instead of \b, so a phrase may end in a symbol.
        choices = "|".join(map(re.escape, words))
        patterns[checks[code]] = re.compile(rf"(?<!\w)(?:{choices})(?!\w)", re.IGNORECASE)
    return patterns


def _is_denied(text: str, match: re.Match[str]) -> bool:
    """True if the words around or inside a match say it did not happen."""
    return bool(
        _DENIED_BEFORE.search(text[: match.start()])
        or _DENIED_INSIDE.search(match.group())
        or _DENIED_AFTER.search(text[match.end() :])
    )


class MeaningSearch(Protocol):
    """Suggests a cause from the meaning of a text, such as ``TextSearch``."""

    def find(self, text: str) -> tuple[str, str] | None:
        """Return the name of a check and a note, or ``None``."""
        ...


def find_text_hints(
    group: EvidenceGroup,
    extra: Mapping[str, re.Pattern[str]] | None = None,
    search: MeaningSearch | None = None,
) -> dict[str, str]:
    """Return, for each check whose cause is mentioned, a note quoting the
    first mention that is not denied. ``extra`` comes from
    ``compile_phrases``. ``search`` is only asked about texts without any known
    phrase, because it does not notice that a phrase is denied."""
    hints: dict[str, str] = {}
    patterns = [*_PATTERNS.items(), *(extra or {}).items()]
    for evidence in group.evidences:
        text = " ".join(str(evidence.description or "").replace("\u2019", "'").split())
        kind = evidence.evidence_type.value
        if search and text and not any(pattern.search(text) for _, pattern in patterns):
            if found := search.find(text):
                hints.setdefault(found[0], f'{kind.capitalize()} text "{text[:120]}" is {found[1]}')
            continue
        for name, pattern in patterns:
            if name in hints:
                continue
            for match in pattern.finditer(text):
                if not _is_denied(text, match):
                    hints[name] = f'Mentioned in {kind} text: "{match.group()}"'
                    break
    return hints

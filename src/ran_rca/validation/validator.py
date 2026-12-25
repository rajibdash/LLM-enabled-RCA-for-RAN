# Author: Rajib Dash
"""Evidence-grounded verification / validation logic.

Implements the "Evidence-Grounded Verification" stage (Section 7.5):
each candidate must be backed by a positive check and by evidence from its
own network layer before it counts as verified. Timing is not checked here;
grouping by time happens in the correlation stage.
"""
from __future__ import annotations

from dataclasses import dataclass

from ran_rca.common.models import EvidenceGroup, RootCauseHypothesis
from ran_rca.reasoning.causes import CHECK_TO_CAUSE, SYMPTOM_CHECKS, count_faults


@dataclass
class ScoringSettings:
    """How evidence problems lower a candidate's score.

    The values are this project's own choices, not taken from the paper.
    """

    #: Taken off for each other fault that the positive checks point to.
    ambiguity_penalty: float = 0.15
    #: Taken off if there is no evidence from the cause's own layer.
    missing_layer_penalty: float = 0.2
    #: Lowest score at which a candidate can be verified.
    verification_threshold: float = 0.5


def verify_hypothesis(
    hypothesis: RootCauseHypothesis,
    group: EvidenceGroup,
    scoring: ScoringSettings | None = None,
) -> RootCauseHypothesis:
    """Validate a single hypothesis against its originating evidence group.

    - Rejects the hypothesis if none of its ``checks`` is positive.
    - Penalizes the score for every *other* fault the checks point to, since
      several possible faults at once indicate ambiguous evidence
      that should lower confidence in any single explanation. Effects such
      as low SINR do not lower the score of a root cause, but a root cause
      does lower theirs. Checks that describe the same fault, such as a full
      cell and too few resource blocks per user, count once.
    - Flags a contradiction if the evidence group has no evidence at all
      for the hypothesis' declared layer.
    """
    scoring = scoring or ScoringSettings()
    checks = hypothesis.checks or {}
    positive_checks = [name for name, value in checks.items() if value]

    if not positive_checks:
        hypothesis.verified = False
        hypothesis.contradicting_evidence.append(
            "No diagnostic check supports this hypothesis"
        )
        hypothesis.score = min(hypothesis.score, 0.1)
        return hypothesis

    # Checks that point to more than one fault reduce confidence in any
    # single hypothesis (ambiguous evidence), matching the paper's note
    # that overlapping RSRP/SINR/neighbor-cell patterns can confuse causes.
    is_symptom = any(CHECK_TO_CAUSE[name][0] == hypothesis.code for name in SYMPTOM_CHECKS)
    competing = positive_checks if is_symptom else [n for n in positive_checks if n not in SYMPTOM_CHECKS]
    ambiguity_penalty = scoring.ambiguity_penalty * max(0, count_faults(competing) - 1)

    layer_evidence = group.by_layer(hypothesis.layer)
    if not layer_evidence and hypothesis.layer.value != "unknown":
        hypothesis.contradicting_evidence.append(
            f"No direct evidence observed at layer '{hypothesis.layer.value}'"
        )
        layer_penalty = scoring.missing_layer_penalty
    else:
        layer_penalty = 0.0

    hypothesis.score = max(0.0, hypothesis.score - ambiguity_penalty - layer_penalty)
    # A hypothesis can only be verified if its score clears the threshold
    # AND there is no unresolved contradicting evidence (e.g. no evidence
    # was observed at its declared layer).
    hypothesis.verified = (
        hypothesis.score >= scoring.verification_threshold
        and not hypothesis.contradicting_evidence
    )
    return hypothesis


def verify_hypotheses(
    hypotheses: list[RootCauseHypothesis],
    group: EvidenceGroup,
    scoring: ScoringSettings | None = None,
) -> list[RootCauseHypothesis]:
    """Verify a batch of hypotheses in place, returning the same list."""
    return [verify_hypothesis(h, group, scoring) for h in hypotheses]


def select_verified(hypotheses: list[RootCauseHypothesis]) -> list[RootCauseHypothesis]:
    """Return only the hypotheses that passed verification, preserving
    their relative order (callers typically rank before verifying)."""
    return [h for h in hypotheses if h.verified]

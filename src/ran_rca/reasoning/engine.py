# Author: Rajib Dash
"""Reasoning engine: candidate root-cause generation and ranking.

Implements the "Hypothesis Generation" stage (Section 7.4) using the
same diagnostic-check style as SEKA-FT's decision-path control
(Section 4.2): structured evidence is first reduced to a small set of
interpretable boolean checks (mobility, scheduling, handovers, coverage
distance, downtilt, interference, faster neighbor, transport), and those checks are used
to generate and score candidate root causes instead of jumping straight
to a single unsupported conclusion.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from ran_rca.common.models import EvidenceGroup, EvidenceLayer, RootCauseHypothesis
from ran_rca.reasoning.added_checks import find_plan_differences
from ran_rca.reasoning.alarms import find_alarms
from ran_rca.reasoning.causes import CHECK_TO_CAUSE, TRANSPORT_FAULTS, same_fault
from ran_rca.reasoning.checks import DiagnosticThresholds, run_diagnostic_checks
from ran_rca.reasoning.decision_path import follow_decision_path
from ran_rca.reasoning.text_hints import MeaningSearch, compile_phrases, find_text_hints
from ran_rca.retrieval.documents import default_documents
from ran_rca.retrieval.retriever import KnowledgeBase


class ReasoningEngine:
    """Generates and ranks candidate root-cause hypotheses from correlated
    evidence, grounding each candidate in retrieved domain knowledge.

    By default every check is considered, so several causes can compete.
    With ``ordered=True`` the engine follows the paper's decision path,
    where the first positive check settles the cause.
    """

    def __init__(
        self,
        knowledge_base: KnowledgeBase | None = None,
        thresholds: DiagnosticThresholds | None = None,
        ordered: bool = False,
        phrases: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Create an engine.

        Args:
            knowledge_base: Source of supporting text. Defaults to the built-in
                sample documents.
            thresholds: Limits for the diagnostic checks. Defaults to the
                values in ``DiagnosticThresholds``.
            ordered: Follow the paper's decision path instead of considering
                every check.
            phrases: Extra text phrases for each cause code, such as
                ``{"M2": ["keeps changing cell"]}``.
        """
        self._phrases = compile_phrases(phrases or {})
        #: Optional search for the meaning of texts. Set it after creation.
        self.text_search: MeaningSearch | None = None
        self.ordered = ordered
        self.knowledge_base = knowledge_base or KnowledgeBase(default_documents())
        self.thresholds = thresholds or DiagnosticThresholds()

    def generate_hypotheses(self, group: EvidenceGroup) -> list[RootCauseHypothesis]:
        """Generate candidate root causes from a correlated evidence group.

        Every check that fires produces a corresponding hypothesis with an
        initial score and supporting evidence drawn from the knowledge
        base; checks that do not fire still appear in every hypothesis'
        ``checks`` dict so later verification can "rule out" alternatives,
        matching the paper's decision-path pruning behavior.
        """
        checks = run_diagnostic_checks(group, self.thresholds)
        if self.ordered:
            # Drop the checks after the first positive one, so that they
            # neither add candidates nor count as ambiguity in validation.
            checks = follow_decision_path(checks)
        elif any(checks.get(name) for name in TRANSPORT_FAULTS):
            # M8 only hints at transport. A measured transport fault says more.
            checks["transport_check"] = False
        # The paper's path uses measurements only, so text cannot add causes to it.
        hints = find_text_hints(group, self._phrases, None if self.ordered else self.text_search)
        alarms = find_alarms(group)
        hypotheses: list[RootCauseHypothesis] = []

        for check_name, (code, description, layer, tag) in CHECK_TO_CAUSE.items():
            if not checks.get(check_name):
                if check_name in hints and not self.ordered:
                    hypotheses.append(self._unconfirmed(check_name, checks, hints[check_name]))
                continue
            kb_hits = self.knowledge_base.search_by_tag(tag)
            supporting = [doc.title for doc in kb_hits]
            if check_name in hints:
                supporting.append(hints[check_name])
            fired = [name for name, value in checks.items() if value]
            for other in sorted(same_fault(check_name, fired) - {check_name}):
                supporting.append(f"Fits with {CHECK_TO_CAUSE[other][0]}: {CHECK_TO_CAUSE[other][1]}")
            supporting += [f"Alarm {alarm.label}" for alarm in alarms if alarm.check == check_name]
            if check_name == "plan_check":
                supporting.extend(find_plan_differences(group) or [])
            hypotheses.append(
                RootCauseHypothesis(
                    code=code,
                    description=description,
                    layer=layer,
                    score=1.0,  # base score; refined during ranking/validation
                    supporting_evidence=supporting,
                    checks=dict(checks),
                    check=check_name,
                    references=self._references(description),
                )
            )

        if not hypotheses:
            # No specific check fired: fall back to a generic, low-confidence
            # "undetermined" hypothesis rather than fabricating a cause.
            hypotheses.append(
                RootCauseHypothesis(
                    code="M0",
                    description="No single dominant cause identified from available checks",
                    layer=EvidenceLayer.UNKNOWN,
                    score=0.1,
                    checks=dict(checks),
                )
            )

        return hypotheses

    def _references(self, description: str) -> list[str]:
        """Name the passages in the user's own documents that fit a cause."""
        return [f"{doc.title} ({doc.source})" for doc in self.knowledge_base.search_files(description)]

    def _unconfirmed(self, check_name: str, checks: dict[str, bool], note: str = "") -> RootCauseHypothesis:
        """Create a candidate that no measurement confirms. The low score and
        the contradiction keep it from ever being verified."""
        code, description, layer, _ = CHECK_TO_CAUSE[check_name]
        return RootCauseHypothesis(
            code=code,
            description=description,
            layer=layer,
            score=0.1,
            supporting_evidence=[note] if note else [],
            contradicting_evidence=["No measurement confirms this cause"],
            checks=dict(checks),
            references=self._references(description),
        )

    def rank(self, hypotheses: list[RootCauseHypothesis]) -> list[RootCauseHypothesis]:
        """Rank candidates by score, descending. Ties are broken by a
        language model's choice, if one was asked, and then by the amount of
        supporting evidence."""
        return sorted(
            hypotheses,
            key=lambda h: (h.score, h.preferred, len(h.supporting_evidence)),
            reverse=True,
        )

    def generate_and_rank(self, group: EvidenceGroup) -> list[RootCauseHypothesis]:
        """Generate and rank candidates in one step, without validation.

        ``run_pipeline`` ranks after validation instead, because validation
        changes the scores.
        """
        return self.rank(self.generate_hypotheses(group))

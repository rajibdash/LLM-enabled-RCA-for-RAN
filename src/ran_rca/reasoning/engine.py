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

from typing import List

from ran_rca.common.models import EvidenceGroup, EvidenceLayer, RootCauseHypothesis
from ran_rca.reasoning.causes import CHECK_TO_CAUSE
from ran_rca.reasoning.checks import DiagnosticThresholds, run_diagnostic_checks
from ran_rca.reasoning.decision_path import follow_decision_path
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
    ) -> None:
        """Create an engine.

        Args:
            knowledge_base: Source of supporting text. Defaults to the built-in
                sample documents.
            thresholds: Limits for the diagnostic checks. Defaults to the
                values in ``DiagnosticThresholds``.
            ordered: Follow the paper's decision path instead of considering
                every check.
        """
        self.ordered = ordered
        self.knowledge_base = knowledge_base or KnowledgeBase(default_documents())
        self.thresholds = thresholds or DiagnosticThresholds()

    def generate_hypotheses(self, group: EvidenceGroup) -> List[RootCauseHypothesis]:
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
        hypotheses: List[RootCauseHypothesis] = []

        for check_name, (code, description, layer, tag) in CHECK_TO_CAUSE.items():
            if not checks.get(check_name):
                continue
            kb_hits = self.knowledge_base.search_by_tag(tag)
            supporting = [doc.title for doc in kb_hits]
            hypotheses.append(
                RootCauseHypothesis(
                    code=code,
                    description=description,
                    layer=layer,
                    score=1.0,  # base score; refined during ranking/validation
                    supporting_evidence=supporting,
                    checks=dict(checks),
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

    def rank(self, hypotheses: List[RootCauseHypothesis]) -> List[RootCauseHypothesis]:
        """Rank candidates by score, descending. Ties are broken by the
        amount of supporting evidence (more supporting evidence ranks
        higher)."""
        return sorted(
            hypotheses,
            key=lambda h: (h.score, len(h.supporting_evidence)),
            reverse=True,
        )

    def generate_and_rank(self, group: EvidenceGroup) -> List[RootCauseHypothesis]:
        """Generate and rank candidates in one step, without validation.

        ``run_pipeline`` ranks after validation instead, because validation
        changes the scores.
        """
        return self.rank(self.generate_hypotheses(group))

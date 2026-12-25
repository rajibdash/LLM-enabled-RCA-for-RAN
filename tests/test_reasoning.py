# Author: Rajib Dash
"""Tests for the diagnostic checks, candidate generation and ranking."""
from datetime import datetime

from ran_rca.common.models import Evidence, EvidenceGroup, EvidenceLayer, EvidenceType
from ran_rca.reasoning.checks import DiagnosticThresholds, run_diagnostic_checks
from ran_rca.reasoning.engine import ReasoningEngine


def _group_with_attributes(entity_id="cell-0", **attrs):
    """Create a group with one physical-layer record holding ``attrs``."""
    group = EvidenceGroup(entity_id=entity_id)
    group.add(
        Evidence(
            source="test",
            evidence_type=EvidenceType.KPI,
            entity_id=entity_id,
            timestamp=datetime(2026, 1, 1, 0, 0, 0),
            attributes=attrs,
            layer=EvidenceLayer.PHYSICAL,
        )
    )
    return group


def test_run_diagnostic_checks_detects_high_speed():
    """Speed above the limit fires only the speed check."""
    group = _group_with_attributes(ue_speed_kmh=50.0)
    checks = run_diagnostic_checks(group)
    assert checks["speed_check"] is True
    assert checks["low_rb_check"] is False


def test_run_diagnostic_checks_detects_low_rb():
    """Too few resource blocks fire the scheduling check."""
    group = _group_with_attributes(scheduled_rbs=100.0)
    checks = run_diagnostic_checks(group, DiagnosticThresholds(low_rb_count=160.0))
    assert checks["low_rb_check"] is True


def test_run_diagnostic_checks_respects_custom_thresholds():
    """A speed under the supplied limit does not fire the check."""
    group = _group_with_attributes(ue_speed_kmh=35.0)
    checks = run_diagnostic_checks(group, DiagnosticThresholds(high_speed_kmh=40.0))
    assert checks["speed_check"] is False


def test_run_diagnostic_checks_detects_interference():
    """A reported PCI collision fires the interference check."""
    group = _group_with_attributes(pci_mod_collision=True)
    checks = run_diagnostic_checks(group)
    assert checks["interference_check"] is True


def test_run_diagnostic_checks_no_interference_without_collision():
    """An explicit "no collision" flag does not fire the check."""
    group = _group_with_attributes(pci_mod_collision=False)
    checks = run_diagnostic_checks(group)
    assert checks["interference_check"] is False


def test_run_diagnostic_checks_detects_transport_cross_layer_issue():
    """Transport evidence next to radio evidence fires the check."""
    group = EvidenceGroup(entity_id="cell-0")
    group.add(
        Evidence(
            source="test",
            evidence_type=EvidenceType.KPI,
            entity_id="cell-0",
            timestamp=datetime(2026, 1, 1, 0, 0, 0),
            layer=EvidenceLayer.PHYSICAL,
        )
    )
    group.add(
        Evidence(
            source="test",
            evidence_type=EvidenceType.KPI,
            entity_id="cell-0",
            timestamp=datetime(2026, 1, 1, 0, 0, 5),
            layer=EvidenceLayer.TRANSPORT,
        )
    )

    checks = run_diagnostic_checks(group)

    assert checks["transport_check"] is True


def test_run_diagnostic_checks_no_transport_issue_without_cross_layer_evidence():
    """Radio evidence alone does not point to transport."""
    group = _group_with_attributes()  # single physical-layer evidence item only
    checks = run_diagnostic_checks(group)
    assert checks["transport_check"] is False


def test_generate_hypotheses_downtilt_case_matches_paper_example():
    """The paper's sample case leaves downtilt as the cause."""
    # Reproduces the paper's illustrative SEKA-FT sample (ID 92TVA88GDA):
    # all mobility/RB/handover/distance checks are False, so the dominant
    # explanation should be the aggressive downtilt (M3).
    group = _group_with_attributes(
        ue_speed_kmh=38.0,
        scheduled_rbs=177.0,
        handover_count=1,
        ue_distance_km=0.0856,
        mechanical_downtilt_deg=30,
    )

    engine = ReasoningEngine()
    hypotheses = engine.generate_hypotheses(group)
    codes = {h.code for h in hypotheses}

    assert "M3" in codes
    assert "M4" not in codes  # speed_check False
    assert "M1" not in codes  # low_rb_check False
    assert "M2" not in codes  # handover_check False (count below threshold)
    assert "M6" not in codes  # distance_check False


def test_generate_hypotheses_fallback_when_no_check_fires():
    """With nothing to go on, the engine reports M0 instead of guessing."""
    group = _group_with_attributes(unrelated_metric=1)
    engine = ReasoningEngine()
    hypotheses = engine.generate_hypotheses(group)
    assert len(hypotheses) == 1
    assert hypotheses[0].code == "M0"


def test_rank_orders_by_score_then_supporting_evidence():
    """Equal scores are ordered by the amount of supporting evidence."""
    engine = ReasoningEngine()
    group = _group_with_attributes(
        ue_speed_kmh=50.0,
        mechanical_downtilt_deg=30,
    )
    hypotheses = engine.generate_hypotheses(group)
    ranked = engine.rank(hypotheses)

    assert len(ranked) >= 2
    # All generated hypotheses start with score 1.0, so ranking falls back
    # to supporting-evidence count (non-increasing order).
    scores_and_support = [(h.score, len(h.supporting_evidence)) for h in ranked]
    assert scores_and_support == sorted(scores_and_support, reverse=True)

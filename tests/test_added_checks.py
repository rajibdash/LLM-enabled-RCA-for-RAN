# Author: Rajib Dash
"""Tests for the five checks this project adds to the paper's causes."""
import pytest

from ran_rca.api.config import load_config
from ran_rca.api.pipeline import run_pipeline
from ran_rca.reasoning.causes import ADDED_CHECKS
from ran_rca.reasoning.decision_path import remaining_causes
from ran_rca.reasoning.engine import ReasoningEngine


def _diagnose(*rows, **options):
    """Diagnose rows of attributes that cover all radio layers."""
    records = [
        {"entity_id": "c", "timestamp": i, "layer": ["physical", "mac", "rrc"], **row}
        for i, row in enumerate(rows)
    ]
    return run_pipeline(records, **options).ranked_hypotheses


@pytest.mark.parametrize(
    ("name", "bad", "limit", "code"),
    [
        ("serving_ss_sinr_db", -0.1, 0, "R1"),
        ("dl_bler_pct", 20.1, 20, "R2"),
        ("mimo_rank", 1.4, 1.5, "R3"),
        ("vswr", 1.6, 1.5, "R4"),
        ("rlf_count", 3, 2, "R5"),
    ],
)
def test_each_check_fires_only_beyond_its_limit(name, bad, limit, code):
    """The cause is verified beyond the limit and absent at it."""
    top = _diagnose({name: bad})[0]
    assert (top.code, top.score, top.verified) == (code, 1.0, True)
    assert top.supporting_evidence
    assert _diagnose({name: limit})[0].code == "M0"


def test_checks_without_data_are_not_shown():
    """False must mean "measured and fine", not "unknown"."""
    assert not ADDED_CHECKS & set(_diagnose({"ue_speed_kmh": 90})[0].checks)
    assert _diagnose({"vswr": 1.1})[0].checks["vswr_check"] is False


@pytest.mark.parametrize(
    "row", [{"vswr": 0}, {"dl_bler_pct": 150}, {"mimo_rank": 0}, {"serving_ss_sinr_db": "n/a"}]
)
def test_impossible_values_are_ignored(row):
    """Placeholders in exports must not look like faults."""
    assert _diagnose(row)[0].code == "M0"


def test_varying_values_are_averaged():
    """One short dip is not a fault, but one high VSWR reading is."""
    assert _diagnose({"serving_ss_sinr_db": -5}, {"serving_ss_sinr_db": 15})[0].code == "M0"
    assert _diagnose({"vswr": 1.1}, {"vswr": 2.0})[0].code == "R4"


def test_effect_ranks_below_its_root_cause():
    """Too much tilt lowers the SINR. Low SINR confirms rather than weakens it."""
    found = _diagnose({"mechanical_downtilt_deg": 30, "serving_ss_sinr_db": -6, "dl_bler_pct": 40})
    assert [(h.code, round(h.score, 2)) for h in found] == [("M3", 1.0), ("R1", 0.7), ("R2", 0.7)]


def test_hardware_fault_competes_with_other_causes():
    """High VSWR is a cause of its own, so it adds ambiguity."""
    found = _diagnose({"mechanical_downtilt_deg": 30, "vswr": 2.4})
    assert {h.code: h.score for h in found} == {"M3": 0.85, "R4": 0.85}


def test_paper_path_is_unchanged():
    """The ordered mode has only the paper's causes."""
    assert remaining_causes({}) == ["M3", "M5", "M7", "M8"]
    top = _diagnose({"vswr": 3, "serving_ss_sinr_db": -9}, engine=ReasoningEngine(ordered=True))[0]
    assert top.code == "M0" and not ADDED_CHECKS & set(top.checks)


def test_only_db_limits_may_be_negative(tmp_path):
    """A SINR limit below zero is normal; other negative limits are mistakes."""
    path = tmp_path / "s.yaml"
    path.write_text("thresholds: {low_sinr_db: -3}")
    engine = load_config(str(path)).build_engine()
    assert _diagnose({"serving_ss_sinr_db": -2}, engine=engine)[0].code == "M0"
    path.write_text("thresholds: {high_vswr: -1}")
    with pytest.raises(ValueError, match="high_vswr"):
        load_config(str(path))


@pytest.mark.parametrize(
    ("text", "code"),
    [("VSWR alarm on sector 2", "R4"), ("Repeated radio link failures", "R5"), ("Poor SINR reported", "R1")],
)
def test_text_can_suggest_them(text, code):
    """Alarm text names the cause without verifying it."""
    top = _diagnose({"description": text})[0]
    assert (top.code, top.verified) == (code, False)

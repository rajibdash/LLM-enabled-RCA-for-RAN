# Author: Rajib Dash
"""Tests for the checks this project adds to the paper's causes."""
import pytest

from ran_rca.api.config import load_config
from ran_rca.api.pipeline import run_pipeline
from ran_rca.reasoning.causes import ADDED_CHECKS, CHECK_TO_CAUSE
from ran_rca.reasoning.checks import DiagnosticThresholds
from ran_rca.reasoning.decision_path import remaining_causes
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.retrieval.retriever import KnowledgeBase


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
        ("serving_ss_rsrp_dbm", -111, -110, "R6"),
        ("prb_utilization_pct", 91, 90, "R7"),
        ("pdcch_utilization_pct", 91, 90, "R8"),
        ("ul_interference_dbm", -104, -105, "R9"),
        ("sync_lost", True, False, "R10"),
        ("sync_lost", "TRUE", "false", "R10"),
        ("handover_failure_pct", 5.1, 5, "R11"),
        ("missing_neighbor_count", 1, 0, "R12"),
        ("branch_rssi_dbm", [-80, -87], [-80, -86], "R15"),
        ("energy_saving_active", True, False, "R17"),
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
    [("VSWR alarm on sector 2", "R4"), ("Repeated radio link failures", "R5"), ("Poor SINR reported", "R1"),
     ("GPS signal lost", "R10"), ("Sleeping cell suspected", "R16"), ("Coverage hole near mall", "R6")],
)
def test_text_can_suggest_them(text, code):
    """Alarm text names the cause without verifying it."""
    top = _diagnose({"description": text})[0]
    assert (top.code, top.verified) == (code, False)


@pytest.mark.parametrize(
    ("row", "code"),
    [
        ({"serving_ss_sinr_db": 20, "dl_mcs": 5}, "R13"),
        ({"serving_ss_sinr_db": 5, "dl_mcs": 5}, "M0"),  # Low modulation fits a modest signal.
        ({"dl_mcs": 5}, "M0"),
        ({"active_carriers": 1, "expected_carriers": 2}, "R14"),
        ({"active_carriers": 2, "expected_carriers": 2}, "M0"),
        ({"active_carriers": 1}, "M0"),
        ({"cell_traffic_gb": 0, "usual_cell_traffic_gb": 50}, "R16"),
        ({"cell_traffic_gb": 20, "usual_cell_traffic_gb": 50}, "M0"),
        ({"cell_traffic_gb": 0, "usual_cell_traffic_gb": 0}, "M0"),
        ({"branch_rssi_dbm": [-80]}, "M0"),
        ({"branch_rssi_dbm": [-80, "n/a", -81]}, "M0"),
        ({"serving_ss_rsrp_dbm": -999}, "M0"),
        ({"energy_saving_active": "maybe"}, "M0"),
    ],
)
def test_checks_that_need_context(row, code):
    """These compare two values, so one alone proves nothing."""
    assert _diagnose(row)[0].code == code


def test_plan_differences_are_named():
    """The report says which setting differs, and ignores formatting."""
    top = _diagnose(
        {"planned_channel_bandwidth_mhz": 100, "planned_beam_scenario": "Default", "planned_x": 1},
        {"channel_bandwidth_mhz": "20", "beam_scenario": "DEFAULT"},
    )[0]
    assert top.code == "R18"
    assert "channel_bandwidth_mhz is 20, planned 100" in top.supporting_evidence
    assert not any("beam_scenario" in item for item in top.supporting_evidence)


def test_only_the_latest_setting_is_compared_with_the_plan():
    """A setting that has been corrected is no longer a difference."""
    rows = [{"planned_height": 30, "height": 20}, {"height": 30.0}]
    assert _diagnose(*rows)[0].code == "M0"


def test_measured_backhaul_fault_replaces_the_transport_hint():
    """M8 says less than R19, so the two do not compete."""
    records = [
        {"entity_id": "c", "timestamp": 0, "layer": ["physical", "transport"], "backhaul_utilization_pct": 98}
    ]
    found = run_pipeline(records).ranked_hypotheses
    assert [(h.code, h.score) for h in found] == [("R19", 1.0)]
    assert run_pipeline(records, engine=ReasoningEngine(ordered=True)).top_hypothesis.code == "M8"


def test_every_cause_has_knowledge_and_settings_match_the_defaults():
    """No cause may lack its explanation, and the sample file must not drift."""
    knowledge = KnowledgeBase()
    assert all(knowledge.search_by_tag(cause[3]) for cause in CHECK_TO_CAUSE.values())
    assert load_config("configs/pipeline.yaml").thresholds == DiagnosticThresholds()

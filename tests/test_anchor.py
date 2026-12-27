# Author: Rajib Dash
"""Checks for the 4G anchor cell of non-standalone 5G (R54 to R57)."""
import pytest

from ran_rca.api.pipeline import run_pipeline

WEAK = {"anchor_rsrp_dbm": -120}


def _codes(*rows):
    """Return the causes found for these records of one or more cells."""
    records = [
        {"entity_id": "c", "timestamp": i, "layer": ["physical", "mac", "rrc"], **row}
        for i, row in enumerate(rows)
    ]
    return [h.code for h in run_pipeline(records).ranked_hypotheses]


@pytest.mark.parametrize("mode", ["NSA", "nsa", "non-standalone", "Non Standalone", "EN-DC", None])
def test_anchor_is_checked_unless_the_cell_is_standalone(mode):
    """Without a stated mode, the anchor values alone are enough."""
    assert _codes({**WEAK, "deployment_mode": mode}) == ["R54"]


@pytest.mark.parametrize("mode", ["SA", "standalone", "Stand-alone"])
def test_standalone_has_no_anchor(mode):
    """Left-over 4G values and the 4G/5G split mean nothing there."""
    row = {**WEAK, "nr_traffic_share_pct": 10, "serving_ss_sinr_db": 20}
    assert _codes({**row, "deployment_mode": mode}) == ["M0"]
    assert set(_codes(row)) == {"R31", "R54"}


def test_records_without_a_mode_follow_their_cell():
    """The mode often comes from a separate settings record."""
    assert _codes({"deployment_mode": "SA"}, WEAK) == ["M0"]
    assert _codes({"deployment_mode": "NSA"}, WEAK) == ["R54"]


def test_one_cell_can_serve_both_kinds_of_users():
    """Only the non-standalone records are judged."""
    good = {"anchor_rsrp_dbm": -80}
    assert _codes({**WEAK, "deployment_mode": "SA"}, {**good, "deployment_mode": "NSA"}) == ["M0"]
    assert _codes({**good, "deployment_mode": "SA"}, {**WEAK, "deployment_mode": "NSA"}) == ["R54"]
    # A record without a mode could belong to either kind, so it still counts.
    assert _codes({"deployment_mode": "SA"}, {"deployment_mode": "NSA"}, WEAK) == ["R54"]


def test_one_standalone_cell_does_not_hide_another_cells_anchor():
    """In a combined incident, the mode belongs to its cell."""
    assert _codes({"entity_id": "a", "deployment_mode": "SA"}, {"entity_id": "b", **WEAK}) == ["R54"]


def test_unknown_mode_is_ignored_with_a_warning(caplog):
    """A typing error must not switch the checks off."""
    assert _codes({**WEAK, "deployment_mode": "option 9"}) == ["R54"]
    assert "not SA or NSA" in caplog.text


def test_weak_anchor_explains_the_lost_5g_part():
    """Both are one fault, and the cause comes before its effect."""
    codes = _codes({**WEAK, "nr_addition_failure_pct": 30, "anchor_handover_count": 5})
    assert set(codes) == {"R54", "R56", "R57"}
    top = run_pipeline([{
        "entity_id": "c", "timestamp": 0, "layer": ["physical", "rrc"], **WEAK, "nr_addition_failure_pct": 30,
    }]).top_hypothesis
    assert (top.code, top.score, top.verified) == ("R54", 1.0, True)


def test_4g_problem_in_a_ticket_is_only_a_hint():
    """Text shows where to look but confirms nothing."""
    text = "SCG failures since Monday"
    records = [{"entity_id": "c", "timestamp": 0, "type": "ticket", "description": text}]
    top = run_pipeline(records).top_hypothesis
    assert (top.code, top.verified) == ("R56", False)

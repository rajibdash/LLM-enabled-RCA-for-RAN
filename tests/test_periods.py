# Author: Rajib Dash
"""Tests for faults that last only a part of a long incident."""
from datetime import datetime

from ran_rca.api.pipeline import run_incidents, run_pipeline
from ran_rca.reasoning.checks import DiagnosticThresholds
from ran_rca.reasoning.engine import ReasoningEngine


def _week(bad, value=99, normal=40, **fields):
    """Build a week of 15-minute counters with some overloaded quarters."""
    return [
        {
            "entity_id": "c",
            "timestamp": i * 900,
            "layer": "mac",
            "prb_utilization_pct": value if i in bad else normal,
            **fields,
        }
        for i in range(672)
    ]


def _hours(hypothesis):
    """Return the periods of a cause in quarters of an hour."""
    return [(start.timestamp() / 900, end.timestamp() / 900) for start, end in hypothesis.periods]


def test_one_bad_hour_in_a_week_is_found():
    """The hour starts at a quarter past, and keeps its full score."""
    result = run_incidents(_week(range(301, 305)))[0]
    top = result.top_hypothesis
    assert (top.code, top.score, top.verified, _hours(top)) == ("R7", 1.0, True, [(301, 304)])
    assert [h.code for h in result.ranked_hypotheses] == ["R7"]  # M0 is gone
    text = result.explain()
    assert "Only during: 1970-01-04T03:15:00+00:00 to 1970-01-04T04:00:00+00:00" in text
    assert "Checks that fired: load_check" in text
    assert len(result.to_dict()["hypotheses"][0]["periods"]) == 1


def test_repeated_faults_are_one_cause_with_several_periods():
    """A busy hour every day is one cause, and long lists are cut short."""
    bad = {day * 96 + quarter for day in range(7) for quarter in range(72, 76)}
    result = run_incidents(_week(bad))[0]
    assert len(result.ranked_hypotheses) == 1
    assert len(result.top_hypothesis.periods) == 7
    assert "; and 4 more" in result.explain()


def test_short_peaks_and_lasting_faults_get_no_period():
    """A quarter of an hour is averaged out. A fault that lasts has no period."""
    assert run_incidents(_week({300}))[0].top_hypothesis.code == "M0"
    top = run_incidents(_week(range(672)))[0].top_hypothesis
    assert (top.code, top.periods) == ("R7", [])


def test_faults_in_different_hours_do_not_compete():
    """Two faults at different times are no ambiguous evidence."""
    records = _week(range(100, 104), dl_bler_pct=1)
    for record in records[400:404]:
        record["dl_bler_pct"] = 80
    found = run_incidents(records)[0].ranked_hypotheses
    assert {(h.code, h.score) for h in found} == {("R7", 1.0), ("R2", 1.0)}


def test_settings_apply_to_every_hour():
    """A normal level recorded at the start is still known days later."""
    setting = {
        "entity_id": "c", "timestamp": 0, "type": "configuration", "layer": "transport",
        "microwave_normal_rx_dbm": -40,
    }
    counters = [
        {
            "entity_id": "c", "timestamp": i * 900, "layer": "transport",
            "microwave_rx_dbm": -51 if 50 <= i < 54 else -40,
        }
        for i in range(200)
    ]
    top = run_incidents([setting, *counters])[0].top_hypothesis
    assert (top.code, _hours(top)) == ("R41", [(50, 53)])


def test_gaps_are_skipped_quickly():
    """Two records a century apart must not be searched hour by hour."""
    start = datetime.now()
    records = [
        {"entity_id": "c", "timestamp": t, "layer": "mac", "prb_utilization_pct": 40}
        for t in (0, 3_000_000_000)
    ]
    assert run_pipeline(records).top_hypothesis.code == "M0"
    assert (datetime.now() - start).total_seconds() < 5


def test_it_can_be_turned_off_and_leaves_the_ordered_path_alone():
    """The paper's path looks at the whole incident only."""
    records = _week(range(300, 304))
    off = ReasoningEngine(thresholds=DiagnosticThresholds(short_fault_minutes=0))
    for engine in (off, ReasoningEngine(ordered=True)):
        assert run_pipeline(records, engine=engine).top_hypothesis.code == "M0"

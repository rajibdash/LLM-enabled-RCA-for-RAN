# Author: Rajib Dash
"""Tests for noticing sudden changes."""
import json
import time

import pytest

from ran_rca.api.live import LiveMonitor
from ran_rca.api.pipeline import run_pipeline
from ran_rca.reasoning.checks import DiagnosticThresholds
from ran_rca.reasoning.engine import ReasoningEngine


def _records(values, name="serving_ss_rsrp_dbm", **fields):
    """Build one record per second."""
    return [
        {"entity_id": "c", "timestamp": i, "layer": "physical", name: value, **fields}
        for i, value in enumerate(values)
    ]


def _changes(values, name="serving_ss_rsrp_dbm", **fields):
    """Return the changes in a series as (time, before, after)."""
    found = run_pipeline(_records(values, name, **fields)).changes
    return [(change.timestamp.timestamp(), change.before, change.after) for change in found]


def test_drop_within_the_limits_is_reported_without_a_cause():
    """A drop to -100 dBm is no weak coverage, but something has happened."""
    result = run_pipeline(_records([-85] * 8 + [-100] * 8))
    assert [h.code for h in result.ranked_hypotheses] == ["M0"]
    text = "Sudden change: serving_ss_rsrp_dbm of c fell from -85 to -100 at 1970-01-01T00:00:08+00:00"
    assert text in result.explain()
    assert json.loads(json.dumps(result.to_dict()))["changes"][0]["after"] == -100


@pytest.mark.parametrize(
    "values",
    [
        [-85] * 20,
        [-85] * 8 + [-90] * 8,  # Too small
        [-85] * 8 + [-110] * 2 + [-85] * 8,  # Outliers
        [-85] * 2 + [-100] * 8,  # Too few earlier values
        list(range(-80, -100, -1)),  # Gradual
        [-80, -95] * 5 + [-88, -103] * 5,  # Within the usual scatter
        [-85] * 8 + [0] * 8,  # Placeholder values
        [],
    ],
)
def test_no_sudden_change(values):
    """Steady, gradual, noisy or unusable values are not reported."""
    assert _changes(values) == []


def test_largest_change_is_reported_once():
    """A fault that starts and ends is one change for each value."""
    assert _changes([-80] * 8 + [-100] * 8 + [-88] * 8) == [(8, -80, -100)]


def test_order_of_the_records_does_not_matter():
    """Exports are not always sorted by time."""
    records = _records([-85] * 8 + [-100] * 8)[::-1]
    assert run_pipeline(records).changes[0].timestamp.timestamp() == 8


def test_normal_jumps_are_left_out():
    """A download that starts is no fault, and idle cells have no error rate."""
    assert _changes([5] * 8 + [80] * 8, "prb_utilization_pct") == []
    assert _changes([0] * 8 + [90] * 8, "dl_bler_pct", prb_utilization_pct=0.1) == []
    assert _changes([0] * 8 + [90] * 8, "dl_bler_pct", prb_utilization_pct=30) == [(8, 0, 90)]


def test_other_cells_are_not_compared():
    """A handover changes the measured cell, and that is not a jump of one."""
    before, after = _records([-85] * 8, serving_pci=1), _records([-100] * 8, serving_pci=2)
    for i, record in enumerate(after):
        record["timestamp"] = 8 + i
    assert run_pipeline(before + after).changes == []


def test_settings_change_the_sensitivity():
    """The limits come from the settings."""
    engine = ReasoningEngine(thresholds=DiagnosticThresholds(sudden_change_db=4, change_samples=3))
    assert run_pipeline(_records([-85] * 3 + [-90] * 3), engine=engine).changes


def test_live_feed_reports_a_change_once():
    """A new change gives a report, even without a cause, and does not repeat."""
    monitor = LiveMonitor()
    reports = []
    for record in _records([-85] * 8 + [-100] * 20):
        monitor.add(record)
        reports += monitor.update()
    assert len(reports) == 1
    assert reports[0].changes[0].attribute == "serving_ss_rsrp_dbm"


def test_long_recordings_are_fast_enough():
    """The time grows with the number of records, not with its square."""
    records = _records([-85 - i % 3 for i in range(20_000)])
    start = time.perf_counter()
    run_pipeline(records)
    assert time.perf_counter() - start < 20  # Usually below 2


def test_short_step_gets_the_time_of_its_first_changed_value():
    """Four changed values make two places equally likely; the later is right."""
    values = [5] * 10 + [60] * 4 + [5] * 10
    records = [{"entity_id": "c", "timestamp": i, "dl_bler_pct": v} for i, v in enumerate(values)]
    assert run_pipeline(records).changes[0].timestamp.timestamp() == 10

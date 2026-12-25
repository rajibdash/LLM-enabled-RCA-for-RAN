# Author: Rajib Dash
"""Tests for diagnosing a continuous feed."""
import json
import signal
import subprocess
import sys
import time

import pytest

from ran_rca.api import cli
from ran_rca.api.live import LiveMonitor, follow

MINUTE = 60


def _record(minute=0, entity="cell-1", layer="mac", **fields):
    """Build one record at the given minute."""
    return {"entity_id": entity, "timestamp": minute * MINUTE, "layer": layer, **fields}


def _feed(monitor, *records):
    """Add records and return the reported causes per incident."""
    for record in records:
        monitor.add(record)
    return [(r.incident_id, [h.code for h in r.ranked_hypotheses]) for r in monitor.update()]


def test_only_changes_are_reported():
    """Healthy: silent. Fault: once. Same fault: silent. Recovery: once."""
    monitor = LiveMonitor("x")
    assert _feed(monitor, _record(0, ue_speed_kmh=10)) == []
    assert _feed(monitor, _record(1, ue_speed_kmh=90)) == [("x/cell-1", ["M4"])]
    assert _feed(monitor, _record(2, ue_speed_kmh=95)) == []
    assert _feed(monitor, _record(30, ue_speed_kmh=10)) == [("x/cell-1", ["M0"])]
    assert _feed(monitor, _record(31, ue_speed_kmh=10)) == []


def test_steady_feed_keeps_only_the_recent_window():
    """Records without a pause do not pile up, and settings are kept."""
    monitor = LiveMonitor()
    tilt = _record(0, layer="physical", type="configuration", mechanical_downtilt_deg=30)
    assert _feed(monitor, tilt) == [("incident-live/cell-1", ["M3"])]
    for minute in range(500):
        assert _feed(monitor, _record(minute, "cell-1", "physical", x=1)) == []
    assert len(monitor._evidence["cell-1"]) == 17  # 15 minutes, both ends, and the tilt


def test_late_records_are_ignored(caplog):
    """An old record must not bring back a past fault."""
    monitor = LiveMonitor()
    _feed(monitor, _record(100, ue_speed_kmh=10))
    assert _feed(monitor, _record(10, ue_speed_kmh=90)) == []
    assert "older than the time window" in caplog.text


def test_connected_entities_are_related():
    """Faults of connected entities refer to each other."""
    monitor = LiveMonitor("x")
    monitor.add(_record(0, type="topology", connected_to=["link-1"]))
    monitor.add(_record(1, ue_speed_kmh=90))
    monitor.add(_record(2, "link-1", "transport", description="Backhaul link is down"))
    monitor.add(_record(2, "cell-7", ue_speed_kmh=90))
    related = {r.incident_id: r.related_incidents for r in monitor.update()}
    assert related == {"x/cell-1": ["x/link-1"], "x/link-1": ["x/cell-1"], "x/cell-7": []}


def test_bad_lines_do_not_stop_the_feed(caplog):
    """Broken JSON, other values and unusable records are skipped."""
    lines = ["{", "[1]", "", '{"entity_id": "c"}', json.dumps(_record(ue_speed_kmh=90))]
    results = list(follow(lines, LiveMonitor(), settle=0.01))
    assert [r.top_hypothesis.code for r in results] == ["M4"]
    assert "not valid JSON" in caplog.text and "not a record" in caplog.text


def test_busy_feed_is_diagnosed_before_it_pauses():
    """Records that never stop arriving still lead to a report in time."""
    def busy():
        """Send a record every 10 ms, for at most 5 seconds."""
        for _ in range(500):
            yield json.dumps(_record(ue_speed_kmh=90))
            time.sleep(0.01)

    started = time.monotonic()
    next(follow(busy(), LiveMonitor(), settle=1.0, max_wait=0.1))
    assert time.monotonic() - started < 3


def test_command_reports_while_the_input_is_open():
    """The real command reports at once and stops cleanly on Ctrl+C."""
    # Programs started in the background ignore Ctrl+C, and so would this one
    # if the tests run there. Restore the normal behavior first.
    code = (
        "import signal, sys; from ran_rca.api.cli import main; "
        "signal.signal(signal.SIGINT, signal.default_int_handler); "
        "sys.exit(main(['-', '--follow', '--json']))"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={"PYTHONPATH": "src"},
    )
    try:
        process.stdin.write(json.dumps(_record(ue_speed_kmh=90)) + "\n")
        process.stdin.flush()
        assert json.loads(process.stdout.readline())["hypotheses"][0]["code"] == "M4"
        assert process.poll() is None
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=10) == 0
        assert process.stderr.read() == ""
    finally:
        process.kill()
        process.communicate()


@pytest.mark.parametrize(
    "arguments",
    [["file.json", "--follow"], ["-", "--follow", "--combine"], ["-", "--follow", "--llm-config", "x"]],
)
def test_unsupported_combinations_are_errors(arguments):
    """Options that make no sense together are refused."""
    with pytest.raises(SystemExit):
        cli.main(arguments)

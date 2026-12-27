# Author: Rajib Dash
"""Tests for warnings about likely mistakes in the data, and missing data."""
import json

import pytest

from ran_rca.api.live import LiveMonitor
from ran_rca.api.pipeline import run_pipeline
from ran_rca.common.models import Evidence
from ran_rca.correlation.correlator import correlate_by_entity
from ran_rca.ingestion.fields import KNOWN_FIELDS
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.llm.engine import build_decision_prompt
from ran_rca.reasoning.checks import run_diagnostic_checks


def _rows(name, *values):
    """Build one record for each value."""
    return [{"entity_id": "c", "timestamp": i, name: value} for i, value in enumerate(values)]


def test_every_field_that_is_read_is_known(monkeypatch):
    """Otherwise a correct field would be reported as unknown."""
    asked = set()
    original = Evidence.get

    def recording(self, key, default=None):
        """Note the name of each field that the code asks for."""
        asked.add(key)
        return original(self, key, default)

    monkeypatch.setattr(Evidence, "get", recording)
    with open("tests/fixtures/labeled_cases.jsonl", encoding="utf-8") as handle:
        for line in handle:
            run_pipeline(json.loads(line)["records"])
    asked = {name for name in asked if not name.startswith("planned_")}
    assert len(asked) > 60
    assert asked <= set(KNOWN_FIELDS)


def test_correct_data_gives_no_warning(caplog):
    """The bundled cases are correct, so nothing may be reported."""
    with open("tests/fixtures/labeled_cases.jsonl", encoding="utf-8") as handle:
        for line in handle:
            run_pipeline(json.loads(line)["records"])
    assert caplog.text == ""


def test_misspelled_field_is_reported_with_a_suggestion(caplog):
    """The warning comes once, not for every record."""
    run_pipeline(_rows("prb_utilisation_pct", 99, 99, 99))
    assert len(caplog.records) == 1
    assert "prb_utilisation_pct (did you mean prb_utilization_pct?)" in caplog.text


def test_settings_with_a_planned_value_are_known(caplog):
    """R18 compares any setting with its plan, whatever its name."""
    run_pipeline([{"entity_id": "c", "timestamp": 0, "bandwidth_mhz": 20, "planned_bandwidth_mhz": 100}])
    assert caplog.text == ""


@pytest.mark.parametrize(
    ("name", "values", "text"),
    [
        ("ue_distance_km", [900], "Check the unit"),  # Meters
        ("serving_ss_rsrp_dbm", [95], "expected -156 to -31"),  # Sign lost
        ("neighbor_rsrp_dbm", [[-90, 0]], "Check the unit"),
        ("prb_utilization_pct", [0.9, 0.95, 0.97, 0.9, 0.92], "multiply it by 100"),
    ],
)
def test_wrong_units_are_reported(caplog, name, values, text):
    """Values that cannot be right, or look like shares, are pointed out."""
    run_pipeline(_rows(name, *values))
    assert len(caplog.records) == 1 and text in caplog.text


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("prb_utilization_pct", [0.01] * 9),  # An idle cell
        ("prb_utilization_pct", [0.9]),  # Too little to judge
        ("dl_bler_pct", [0.5] * 9),  # Low error rates are normal
        ("mechanical_downtilt_deg", [255]),  # Common code for "default"
    ],
)
def test_believable_values_are_not_reported(caplog, name, values):
    """Unusual but possible values give no warning."""
    run_pipeline(_rows(name, *values))
    assert caplog.text == ""


def test_live_feed_warns_once(caplog):
    """A feed repeats the same mistake in every record."""
    monitor = LiveMonitor()
    for record in _rows("sped_kmh", 1, 2, 3):
        monitor.add(record)
        monitor.update()
    assert caplog.text.count("sped_kmh") == 1


def test_missing_data_is_not_shown_as_a_negative_check():
    """Only checks with data can have been fine."""
    records = _rows("ue_speed_kmh", 30)
    result = run_pipeline(records)
    text = result.explain()
    assert "Checks that did not fire: speed_check\n" in text
    assert "Checks without data: low_rb_check, handover_check, distance_check, downtilt_check" in text
    assert "speed_check" not in result.to_dict()["checks_without_data"]


def test_all_data_present_gives_no_such_line():
    """The line only appears if something is missing."""
    records = [
        {
            "entity_id": "c", "timestamp": 0, "layer": "transport", "ue_speed_kmh": 3, "scheduled_rbs": 200,
            "handover_count": 0, "ue_distance_km": 0.5, "digital_tilt_deg": 3, "pci_mod_collision": False,
            "downlink_throughput_mbps": 700, "neighbor_throughput_mbps": 100,
        }
    ]
    assert "without data" not in run_pipeline(records).explain()


def test_model_is_told_what_was_not_measured():
    """A language model must not read missing data as a good result."""
    group = correlate_by_entity(normalize_records(_rows("ue_speed_kmh", 30)))["c"][0]
    prompt = build_decision_prompt(group, run_diagnostic_checks(group), ["M1"], [])
    fine, missing = prompt.split("Measured and fine: ")[1].split("\n")[:2]
    assert fine == "speed_check"
    assert missing.startswith("Not measured: ") and "handover_check" in missing


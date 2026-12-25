# Author: Rajib Dash
"""End-to-end tests for ``run_pipeline``."""
import json
from pathlib import Path

from ran_rca.api.pipeline import run_pipeline

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_incident.json"


def _load_sample_records():
    """Load the raw records of the bundled sample incident."""
    with open(FIXTURE_PATH, encoding="utf-8") as handle:
        return json.load(handle)["records"]


def test_pipeline_end_to_end_smoke():
    """The sample incident yields a verified downtilt diagnosis."""
    records = _load_sample_records()

    result = run_pipeline(records, incident_id="smoke-test")

    assert result.incident_id == "smoke-test"
    assert result.ranked_hypotheses, "pipeline should produce at least one hypothesis"

    top = result.top_hypothesis
    assert top is not None
    # The fixture reproduces the paper's downtilt scenario: all mobility/RB/
    # handover/distance checks are False, so the top verified hypothesis
    # should be the aggressive-downtilt cause (M3).
    assert top.code == "M3"
    assert top.verified is True

    explanation = result.explain()
    assert "smoke-test" in explanation
    assert "M3" in explanation


def test_pipeline_handles_empty_input_gracefully():
    """No input gives an empty result, not an error."""
    result = run_pipeline([], incident_id="empty-test")
    assert result.ranked_hypotheses == []
    assert "no root cause candidates" in result.explain()


def test_pipeline_skips_unparsable_records_without_crashing():
    """A valid record is still diagnosed next to a broken one."""
    records = [
        {"entity_id": "cell-1"},  # missing timestamp
        {
            "entity_id": "cell-1",
            "timestamp": "2026-01-01T00:00:00",
            "type": "kpi",
            "ue_speed_kmh": 10.0,
        },
    ]

    result = run_pipeline(records, incident_id="partial-test")

    assert result.ranked_hypotheses  # still produces a result from the valid record


def test_report_lists_the_checks_only_once():
    """Each candidate names its own check; the full list appears once."""
    record = {"entity_id": "c", "timestamp": 0, "layer": "mac", "ue_speed_kmh": 90, "scheduled_rbs": 50}
    result = run_pipeline([record])
    report = result.explain()
    assert len(result.ranked_hypotheses) == 2
    assert report.count("Checks that fired: speed_check, low_rb_check\n") == 1
    assert report.count("distance_check") == 1
    assert "Found by: speed_check" in report and "Found by: low_rb_check" in report
    # One candidate on its own, and the JSON output, keep every result.
    assert "distance_check=False" in result.top_hypothesis.explain()
    assert all("distance_check" in item["checks"] for item in result.to_dict()["hypotheses"])


def test_report_without_a_cause_says_that_no_check_fired():
    """An undetermined result has no check behind it."""
    report = run_pipeline([{"entity_id": "c", "timestamp": 0}]).explain()
    assert "Checks that fired: none" in report
    assert "Found by" not in report

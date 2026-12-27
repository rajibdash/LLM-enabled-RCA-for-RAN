# Author: Rajib Dash
"""Regression tests: messy operator data must not stop the pipeline."""
from datetime import UTC, datetime, timedelta, timezone

import pytest

from ran_rca.api.pipeline import run_incidents, run_pipeline
from ran_rca.common.numbers import to_number
from ran_rca.ingestion.normalizer import normalize_record, normalize_records


def _record(timestamp="2026-01-01T00:00:00", **fields):
    """Create a MAC-layer record with optional extra fields."""
    return {"entity_id": "cell-0", "timestamp": timestamp, "layer": "mac", **fields}


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-01T00:00:00",
        "2026-01-01T00:00:00Z",
        "2026-01-01T02:00:00+02:00",
        1767225600,
        datetime(2026, 1, 1),
        datetime(2026, 1, 1, 2, tzinfo=timezone(timedelta(hours=2))),
    ],
)
def test_timestamps_are_normalized_to_utc(value):
    """Every supported style describes the same instant in UTC."""
    parsed = normalize_record(_record(value)).timestamp
    assert parsed == datetime(2026, 1, 1, tzinfo=UTC)
    assert parsed.utcoffset() == timedelta(0)


def test_pipeline_accepts_mixed_timestamp_styles():
    """Mixing styles used to stop the run with a ``TypeError``."""
    result = run_pipeline(
        [
            _record("2026-01-01T00:00:00", ue_speed_kmh=90),
            _record("2026-01-01T00:00:05Z"),
            _record(1767225610),
        ]
    )
    assert result.top_hypothesis.code == "M4"


def test_out_of_range_timestamp_is_skipped():
    """A number too large to be a date drops only that record."""
    assert len(normalize_records([_record(1e300), _record()])) == 1


@pytest.mark.parametrize(
    "field, value, code",
    [
        ("ue_speed_kmh", "90", "M4"),
        ("scheduled_rbs", "120.5", "M1"),
        ("handover_count", "4", "M2"),
        ("ue_distance_km", "1.5", "M6"),
        ("mechanical_downtilt_deg", "30", "M3"),
    ],
)
def test_numeric_text_is_converted(field, value, code):
    """Numbers stored as text trigger the same cause as real numbers."""
    result = run_pipeline([_record(**{field: value})])
    assert [h.code for h in result.ranked_hypotheses] == [code]


@pytest.mark.parametrize("value", ["n/a", "", "nan", float("inf"), True, [90]])
def test_unusable_kpi_is_ignored_with_warning(value, caplog):
    """One bad value is reported, and the other evidence is still used."""
    result = run_pipeline([_record(ue_speed_kmh=value), _record(scheduled_rbs=100)])
    assert [h.code for h in result.ranked_hypotheses] == ["M1"]
    assert "ue_speed_kmh" in caplog.text


@pytest.mark.parametrize(
    ("text", "number"),
    [("99,5", 99.5), ("-0,123", -0.123), (" 12,3456 ", 12.3456), ("1,234", None), ("1,234.5", None),
     ("1,2,3", None), ("1.5", 1.5)],
)
def test_decimal_comma(text, number):
    """1,234 could also mean 1234, so it is refused instead of guessed."""
    if number is None:
        with pytest.raises(ValueError):
            to_number(text)
    else:
        assert to_number(text) == number


def test_spaces_around_a_name_are_ignored_and_case_is_reported(caplog):
    """Both spellings stay separate, because both could exist."""
    names = ["Cell-1", " Cell-1 ", "cell-1"]
    results = run_incidents([{"entity_id": n, "timestamp": 0, "ue_speed_kmh": 90} for n in names], "x")
    assert [r.incident_id for r in results] == ["x/Cell-1", "x/cell-1"]
    assert "Cell-1 and cell-1" in caplog.text


@pytest.mark.parametrize(
    ("fields", "code"),
    [({"scheduled_rbs": 100}, "M1"), ({"scheduled_rbs": 100, "carrier_rbs": 106}, "M0"),
     ({"scheduled_rbs": 50, "carrier_rbs": 106}, "M1"), ({"scheduled_rbs": 165, "carrier_rbs": 273}, "M0"),
     ({"scheduled_rbs": 159, "carrier_rbs": 273}, "M1")],
)
def test_narrow_carrier_has_a_lower_limit(fields, code):
    """A carrier with 106 resource blocks can never reach the paper's 160."""
    record = {"entity_id": "c", "timestamp": 0, "layer": "mac", **fields}
    assert run_pipeline([record]).top_hypothesis.code == code

# Author: Rajib Dash
"""Regression tests: messy operator data must not stop the pipeline."""
from datetime import datetime, timedelta, timezone

import pytest

from ran_rca.api.pipeline import run_pipeline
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
    assert parsed == datetime(2026, 1, 1, tzinfo=timezone.utc)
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

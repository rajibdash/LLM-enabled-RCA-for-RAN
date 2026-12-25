# Author: Rajib Dash
"""Tests for separating incidents, settings files, JSON output and CLI errors."""
import json
from pathlib import Path

import pytest

from ran_rca.api.cli import main
from ran_rca.api.config import PipelineConfig, load_config
from ran_rca.api.pipeline import run_incidents, run_pipeline
from ran_rca.common.models import EvidenceType
from ran_rca.ingestion.normalizer import normalize_record
from ran_rca.retrieval.retriever import KnowledgeBase
from ran_rca.validation.validator import ScoringSettings

ROOT = Path(__file__).parent.parent
SAMPLE = str(ROOT / "tests" / "fixtures" / "sample_incident.json")
DAY = 86400


def _record(entity="cell-1", timestamp=0, layer="mac", **fields):
    """Create a record; ``timestamp`` is in seconds."""
    return {"entity_id": entity, "timestamp": timestamp, "layer": layer, **fields}


def _tilt(degrees, timestamp=0, entity="cell-1"):
    """Create an engineering record that sets the antenna downtilt."""
    return _record(
        entity, timestamp, "physical", type="engineering_parameter", mechanical_downtilt_deg=degrees
    )


def _summary(results):
    """Reduce results to ``{incident name: [cause codes]}``."""
    return {r.incident_id: [h.code for h in r.ranked_hypotheses] for r in results}


def _config(tmp_path, text):
    """Write a settings file and return its path."""
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_cells_and_times_are_diagnosed_separately():
    """Unrelated faults no longer end up in one diagnosis."""
    records = [
        _record("cell-1", 0, ue_speed_kmh=90),
        _record("cell-1", 60 * DAY, scheduled_rbs=10),
        _record("cell-2", 0, "rrc", handover_count=5),
    ]
    assert _summary(run_incidents(records, "x")) == {
        "x/cell-1/1": ["M4"],
        "x/cell-1/2": ["M1"],
        "x/cell-2": ["M2"],
    }


def test_run_pipeline_still_combines_related_records():
    """A cell and its transport link can be diagnosed together on request."""
    records = [_record("cell-1"), _record("link-1", layer="transport")]
    result = run_pipeline(records)
    assert result.top_hypothesis.code == "M8"
    assert result.entities == ["cell-1", "link-1"]


def test_earlier_settings_apply_to_a_later_incident():
    """Antenna tilt recorded long before a fault still counts as evidence,
    but does not stretch the reported period."""
    results = run_incidents([_tilt(30), _record(timestamp=30 * DAY, layer="physical", x=1)], "x")
    assert _summary(results) == {"x": ["M3"]}
    assert results[0].window_start == results[0].window_end


def test_only_the_setting_in_force_counts():
    """Each incident uses the tilt that applied at its own time."""
    records = [
        _tilt(30),
        _record(timestamp=DAY, x=1),
        _tilt(5, 2 * DAY),
        _record(timestamp=3 * DAY, x=1),
    ]
    assert _summary(run_incidents(records, "x")) == {"x/cell-1/1": ["M3"], "x/cell-1/2": ["M0"]}


def test_settings_alone_and_no_records():
    """Settings without events give one result; no records give none."""
    assert _summary(run_incidents([_tilt(30), _tilt(25, DAY)], "x")) == {"x": ["M3"]}
    assert run_incidents([]) == []


def test_unknown_type_and_layer_are_reported(caplog):
    """Mislabeled data is kept but no longer passes silently as a KPI."""
    evidence = normalize_record(_record(type="kpii", layer="fizzical"))
    assert evidence.evidence_type == EvidenceType.UNKNOWN
    assert "kpii" in caplog.text and "fizzical" in caplog.text


def test_scoring_can_be_changed():
    """A stricter penalty lowers the score of competing causes."""
    records = [_record(ue_speed_kmh=90, scheduled_rbs=10)]
    assert run_pipeline(records).top_hypothesis.score == pytest.approx(0.85)
    strict = run_pipeline(records, scoring=ScoringSettings(ambiguity_penalty=0.6))
    assert strict.top_hypothesis.score == pytest.approx(0.4)
    assert not strict.top_hypothesis.verified


def test_bundled_settings_match_the_defaults():
    """The example file documents the real default values."""
    assert load_config(str(ROOT / "configs" / "pipeline.yaml")) == PipelineConfig()


def test_settings_file_is_applied(tmp_path, capsys):
    """Thresholds and extra knowledge from a file reach the report."""
    path = _config(
        tmp_path,
        "thresholds: {aggressive_downtilt_deg: 40}\n"
        "knowledge: [{doc_id: a, title: My guide, text: t, tags: [mobility]}]\n",
    )
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps([_record(ue_speed_kmh=90, mechanical_downtilt_deg=30)]))
    assert main([str(evidence), "--config", path]) == 0
    output = capsys.readouterr().out
    assert "My guide" in output and "candidate M3" not in output


@pytest.mark.parametrize(
    "text",
    [
        "threshold: {}",
        "thresholds: {high_sped_kmh: 1}",
        "scoring: {ambiguity_penalty: high}",
        "scoring: {ambiguity_penalty: -1}",
        "ordered: 1",
        "time_window_minutes: soon",
        "knowledge: [{title: no id}]",
        "[1, 2]",
        "a: [",
    ],
)
def test_invalid_settings_are_rejected(tmp_path, text):
    """Typing mistakes and wrong values are errors, not silently ignored."""
    with pytest.raises(ValueError):
        load_config(_config(tmp_path, text))


def test_json_output(capsys):
    """``--json`` prints data that other programs can read."""
    assert main([SAMPLE, "--json"]) == 0
    incident = json.loads(capsys.readouterr().out)["incidents"][0]
    assert incident["entities"] == ["cell-0"]
    assert incident["hypotheses"][0]["code"] == "M3"


def test_combine_option(tmp_path, capsys):
    """``--combine`` gives one report for all entities."""
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps([_record("a"), _record("b")]))
    main([str(path)])
    assert capsys.readouterr().out.count("Root Cause Analysis") == 2
    main([str(path), "--combine"])
    assert capsys.readouterr().out.count("Root Cause Analysis") == 1


@pytest.mark.parametrize("content", [None, "not json", "5", '{"other": []}'])
def test_bad_input_file_gives_a_short_error(tmp_path, capsys, content):
    """A missing or malformed file ends with a message, not a traceback."""
    path = tmp_path / "evidence.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(SystemExit) as error:
        main([str(path)])
    assert error.value.code == 2
    assert "cannot read" in capsys.readouterr().err


def test_empty_knowledge_base_stays_empty():
    """An explicitly empty list no longer loads the built-in documents."""
    assert KnowledgeBase([]).all() == []

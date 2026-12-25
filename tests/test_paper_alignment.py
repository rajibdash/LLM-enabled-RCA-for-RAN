# Author: Rajib Dash
"""Tests for behavior taken directly from the paper."""
import json
from pathlib import Path

import pytest

from ran_rca.api.cli import main
from ran_rca.api.pipeline import run_pipeline
from ran_rca.correlation.correlator import correlate_by_entity
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.prompts.templates import (
    build_context_block,
    build_hypothesis_prompt,
    build_two_step_explanation,
)
from ran_rca.reasoning.decision_path import follow_decision_path, remaining_causes
from ran_rca.reasoning.engine import ReasoningEngine

SAMPLE = Path(__file__).parent / "fixtures" / "sample_incident.json"


def _record(layer="physical", **fields):
    """Create a record for one cell with optional extra fields."""
    return {"entity_id": "cell-0", "timestamp": "2026-01-01T00:00:00", "layer": layer, **fields}


def _codes(*records, ordered=False):
    """Run the pipeline and return the cause codes, best first."""
    result = run_pipeline(list(records), engine=ReasoningEngine(ordered=ordered))
    return [h.code for h in result.ranked_hypotheses]


def _sample_group():
    """Load the paper's sample case as one evidence group."""
    records = json.loads(SAMPLE.read_text(encoding="utf-8"))["records"]
    return correlate_by_entity(normalize_records(records))["cell-0"][0]


@pytest.mark.parametrize(
    "serving, neighbors, expected",
    [(0, [20, 4], "M0"), (0, [20, 30], "M5"), (31, 61, "M5"), ("1", ["31"], "M5"), (1, ["x", None], "M0")],
)
def test_pci_mod_30_rule(serving, neighbors, expected):
    """M5: cells clash when their PCIs are equal modulo 30."""
    assert _codes(_record(serving_pci=serving, neighbor_pcis=neighbors)) == [expected]


@pytest.mark.parametrize("neighbor, expected", [(500, "M7"), (400, "M0"), (300, "M0"), ("500", "M7")])
def test_faster_neighbor(neighbor, expected):
    """M7: the neighbor must be strictly faster than the serving cell."""
    record = _record(downlink_throughput_mbps=400, neighbor_throughput_mbps=neighbor)
    assert _codes(record) == [expected]


@pytest.mark.parametrize("ordered", [False, True])
def test_paper_sample_is_diagnosed_as_m3(ordered):
    """Both modes reach the paper's answer for its sample case."""
    records = json.loads(SAMPLE.read_text(encoding="utf-8"))["records"]
    assert _codes(*records, ordered=ordered) == ["M3"]


def test_ordered_path_stops_at_first_positive_check():
    """High speed settles the cause before the later checks are reached."""
    record = _record(layer="mac", ue_speed_kmh=62, scheduled_rbs=120, handover_count=4)
    assert _codes(record, ordered=True) == ["M4"]
    assert sorted(_codes(record)) == ["M1", "M2", "M4"]


def test_ordered_path_visits_and_remaining_causes():
    """The path records what it looked at and which causes are left."""
    assert follow_decision_path({"low_rb_check": True, "handover_check": True}) == {
        "speed_check": False,
        "low_rb_check": True,
    }
    assert remaining_causes({"distance_check": True}) == ["M6"]
    assert remaining_causes({}) == ["M3", "M5", "M7", "M8"]


def test_context_uses_canonical_blocks_in_order():
    """Blocks keep a fixed order, and missing values are shown as such."""
    text = build_context_block(_sample_group())
    titles = [
        "Selected Serving Cell:",
        "Bottleneck Snapshot:",
        "UE Global State:",
        "Trajectory-Level Events:",
        "Serving Cell Engineering Parameters:",
        "Other Evidence:",
    ]
    positions = [text.index(title) for title in titles]
    assert positions == sorted(positions)
    assert "scheduled_rbs: 177.0" in text
    assert "neighbor_throughput_mbps: not available" in text
    assert "Downlink throughput below 600 Mbps threshold" in text


def test_prompt_contains_context_and_candidates():
    """The prompt includes the evidence and lettered candidate causes."""
    prompt = build_hypothesis_prompt(_sample_group(), ["Downtilt", "Speed"])
    assert "Bottleneck Snapshot:" in prompt
    assert "A: Downtilt" in prompt and "B: Speed" in prompt


def test_two_step_explanation_follows_paper_format():
    """The explanation has the two steps and final decision of Fig. 3."""
    records = json.loads(SAMPLE.read_text(encoding="utf-8"))["records"]
    result = run_pipeline(records, engine=ReasoningEngine(ordered=True))
    text = build_two_step_explanation(result.top_hypothesis)
    assert text.startswith("[Step 1]: speed_check: False. low_rb_check: False.")
    assert "[Step 2]: Ruled out: M4" in text
    assert text.endswith("Final decision: M3")


def test_cli_ordered_option(tmp_path, capsys):
    """``--ordered`` reports one cause where the default reports two."""
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps([_record(layer="mac", ue_speed_kmh=62, scheduled_rbs=120)]))
    assert main([str(path), "--ordered"]) == 0
    output = capsys.readouterr().out
    assert "M4" in output and "M1" not in output

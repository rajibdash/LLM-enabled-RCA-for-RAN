# Author: Rajib Dash
"""Tests for training-example building and the paper's evaluation measures."""
import json
from pathlib import Path

import pytest

from ran_rca.api.pipeline import run_pipeline
from ran_rca.correlation.correlator import correlate_by_entity
from ran_rca.evaluation import metrics
from ran_rca.ingestion.normalizer import normalize_records
from ran_rca.reasoning.decision_path import average_candidates
from ran_rca.training.examples import build_training_example, write_jsonl

SAMPLE = Path(__file__).parent / "fixtures" / "sample_incident.json"
RECORDS = json.loads(SAMPLE.read_text(encoding="utf-8"))["records"]


def _group():
    """Load the paper's sample case as one evidence group."""
    return correlate_by_entity(normalize_records(RECORDS))["cell-0"][0]


def test_average_candidates_matches_paper():
    """The values are the ones reported in Fig. 5f."""
    assert average_candidates() == [8, 6.25, 4.75, 3.5, 2.5]


def test_symptom_uses_paper_target():
    """Throughput is compared with the 600 Mbps threshold and reported."""
    result = run_pipeline(RECORDS)
    assert result.symptom == "Lowest downlink throughput 420.88 Mbps, below the 600 Mbps threshold"
    assert result.symptom in result.explain()
    healthy = run_pipeline([dict(entity_id="a", timestamp=0, downlink_throughput_mbps=700)])
    assert "not below" in healthy.symptom


def test_training_example_follows_paper_sample(tmp_path):
    """The example has the paper's fields, check order and decision."""
    example = build_training_example("sample", _group(), "M3")
    assert list(example) == ["id", "input_text", "explanation", "final_decision"]
    assert "M7: A neighboring cell provides higher throughput." in example["input_text"]
    assert "Bottleneck Snapshot:" in example["input_text"]
    assert example["explanation"].startswith(
        "[Step 1]: speed_check: False. low_rb_check: False. "
        "handover_check: False. distance_check: False. [Step 2]:"
    )
    assert "Ruled out: M4, M1, M2, M6." in example["explanation"]
    assert example["final_decision"] == "M3"
    path = tmp_path / "train.jsonl"
    assert write_jsonl([example, example], str(path)) == 2
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[1]) == example


def test_training_example_rejects_unknown_label():
    """A label outside M1 to M7 is refused."""
    with pytest.raises(ValueError):
        build_training_example("x", _group(), "M9")


def test_accuracy_and_macro_f1():
    """Results match values worked out by hand."""
    labels, predictions = ["a", "a", "b", "c"], ["a", "b", "b", "a"]
    assert metrics.accuracy(labels, predictions) == 0.5
    assert metrics.macro_f1(labels, predictions) == pytest.approx((0.5 + 2 / 3 + 0) / 3)
    assert metrics.accuracy_by_cause(labels, predictions) == {"a": 0.5, "b": 1.0, "c": 0.0}


def test_path_consistency_counts_missing_as_wrong():
    """A check the model never reported does not count as correct."""
    expected = [{"speed_check": True}, {"speed_check": False}]
    assert metrics.path_consistency(expected, [{"speed_check": True}, {}]) == {"speed_check": 0.5}


def test_confidence_interval_for_ten_runs():
    """Ten runs use the t value for nine degrees of freedom, 2.262."""
    center, half = metrics.confidence_interval_95([0, 1] * 5)
    assert center == 0.5
    assert half == pytest.approx(2.262 * (10 * 0.25 / 9) ** 0.5 / 10**0.5)


def test_mcnemar_exact():
    """Six one-sided disagreements give p = 2 / 2**6; none give p = 1."""
    labels = ["y"] * 10
    first, second = ["y"] * 10, ["y"] * 4 + ["n"] * 6
    assert metrics.mcnemar_exact(labels, first, second) == pytest.approx(2 / 2**6)
    assert metrics.mcnemar_exact(labels, first, first) == 1.0


def test_permutation_test():
    """A large difference is significant, and no difference is not."""
    labels = ["a", "b"] * 20
    wrong = ["b", "a"] * 20
    assert metrics.permutation_test_macro_f1(labels, labels, wrong, rounds=300) < 0.01
    assert metrics.permutation_test_macro_f1(labels, labels, labels, rounds=50) == 1.0


def test_holm_bonferroni():
    """Adjusted values never decrease as the raw values increase."""
    assert metrics.holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_metrics_reject_bad_input():
    """Mismatched, empty or too-short input raises an error."""
    with pytest.raises(ValueError):
        metrics.accuracy(["a"], [])
    with pytest.raises(ValueError):
        metrics.macro_f1([], [])
    with pytest.raises(ValueError):
        metrics.confidence_interval_95([0.5])

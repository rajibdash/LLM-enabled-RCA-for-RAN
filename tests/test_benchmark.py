# Author: Rajib Dash
"""Tests for measuring accuracy on labeled cases."""
import json

import pytest

from ran_rca.api import evaluate_cli
from ran_rca.evaluation.benchmark import load_cases

SAMPLE = "tests/fixtures/labeled_cases.jsonl"


def _line(label="M4", **fields):
    """Build one case line that shows excessive speed."""
    record = {"entity_id": "c", "timestamp": 0, "layer": "mac", "ue_speed_kmh": 90}
    return json.dumps({"label": label, "records": [record], **fields})


def test_command_reports_the_made_up_cases(capsys):
    """Each made-up case shows one clear fault or none, so all are right."""
    assert evaluate_cli.main([SAMPLE, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["cases"], result["accuracy"], result["wrong"]) == (67, 1.0, [])


def test_wrong_and_undecided_cases_are_counted(tmp_path, capsys):
    """Wrong answers and cases without a cause lower the accuracy."""
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join([_line(id="a"), _line("M1", id="b"), "", _line("M3", id="c", records=[])]))
    assert evaluate_cli.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "Accuracy:  0.333" in out and "Undecided: 1" in out
    assert "Wrong: b is M1, predicted M4" in out


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", '{"label": "M1"}', '{"label": "C1", "records": []}', '{"label": "M1", "records": 3}'],
)
def test_bad_case_files_are_rejected(tmp_path, text):
    """A bad line is an error, since skipping it would distort the result."""
    path = tmp_path / "cases.jsonl"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_cases(str(path))


def test_false_alarms_are_counted(tmp_path, capsys):
    """A healthy case is right without a cause, and a false alarm with one."""
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join([_line("healthy", records=[]), _line("healthy"), _line("M4")]))
    assert evaluate_cli.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "False alarms: 1 of 2 healthy cases (M4: 1)" in out
    assert "Accuracy:  0.667" in out and "Undecided: 0" in out

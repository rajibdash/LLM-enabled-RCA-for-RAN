# Author: Rajib Dash
"""Tests for the standard O-RAN and 3GPP alarms."""
import json

import pytest

from ran_rca.api.pipeline import run_pipeline
from ran_rca.reasoning.alarm_lists import ORAN_FAULTS, PROBABLE_CAUSES
from ran_rca.reasoning.causes import CHECK_TO_CAUSE


def _run(**fields):
    """Diagnose a single alarm record."""
    return run_pipeline([{"entity_id": "ru-1", "timestamp": 0, "type": "alarm", **fields}])


def _check(number):
    """Return the check of a 3GPP probable cause."""
    return next(check for code, _, check in PROBABLE_CAUSES if code == number)


def test_lists_are_complete_and_refer_to_real_checks():
    """All 41 common O-RAN alarms are listed, and no number appears twice."""
    assert list(ORAN_FAULTS) == list(range(1, 42))
    numbers = [number for number, _, _ in PROBABLE_CAUSES]
    assert len(numbers) == len(set(numbers)) == 205
    checks = {fault.check for fault in ORAN_FAULTS.values()} | {check for _, _, check in PROBABLE_CAUSES}
    assert checks - {""} <= set(CHECK_TO_CAUSE)


@pytest.mark.parametrize("number", ORAN_FAULTS)
def test_each_oran_alarm_leads_to_its_cause(number):
    """A critical alarm supports its cause; the others are only listed."""
    result = _run(oran_fault_id=number, alarm_severity="critical")
    check = ORAN_FAULTS[number].check
    assert result.top_hypothesis.code == (CHECK_TO_CAUSE[check][0] if check else "M0")
    assert ORAN_FAULTS[number].name in result.explain()


@pytest.mark.parametrize(
    ("number", "check"),
    [
        (8, "link_alarm_check"), (66, "sync_check"), (106, "power_check"), (107, "temperature_check"),
        (108, ""), (109, ""), (120, "site_check"), (121, "site_check"), (123, "temperature_check"),
        (124, "site_check"), (126, ""), (130, "site_check"), (156, "software_check"), (308, "load_check"),
        (529, "hardware_check"), (564, "baseband_check"), (701, ""),
    ],
)
def test_3gpp_numbers_have_the_right_check(number, check):
    """Neighboring numbers in the list are easily mixed up."""
    assert _check(number) == check


@pytest.mark.parametrize("cause", [8, "8", 8.0, "Loss of signal", "lossOfSignal", "LOS"])
def test_3gpp_cause_can_be_a_number_or_a_name(cause):
    """Systems write the same probable cause in different ways."""
    assert _run(probable_cause=cause).top_hypothesis.code == "R52"


@pytest.mark.parametrize(
    "fields",
    [{"alarm_cleared": True}, {"alarm_cleared": "true"}, {"alarm_severity": "cleared"},
     {"alarm_severity": "Minor"}, {"alarm_severity": "WARNING"}],
)
def test_ended_and_minor_alarms_are_only_listed(fields):
    """The unit works, so the alarm does not explain low throughput."""
    result = _run(oran_fault_id=27, **fields)
    assert result.top_hypothesis.code == "M0"
    assert len(result.alarms) == 1


@pytest.mark.parametrize(
    ("fields", "text"),
    [({"oran_fault_id": 1000}, "O-RAN 1000 (vendor-specific)"), ({"oran_fault_id": 42}, "O-RAN 42 (unknown)"),
     ({"oran_fault_id": "x"}, "O-RAN x (unknown)"), ({"probable_cause": "Gremlins"}, "Gremlins (unknown)"),
     ({"probable_cause": True}, "True (unknown)")],
)
def test_other_alarms_are_listed_without_a_cause(fields, text):
    """An alarm that is not in the lists is shown, not guessed."""
    result = _run(**fields)
    assert result.top_hypothesis.code == "M0"
    assert f"Alarm: {text}" in result.explain()


def test_repeated_alarm_is_listed_once():
    """The same alarm of two sources stays separate."""
    records = [
        {"entity_id": "ru-1", "timestamp": i, "type": "alarm", "oran_fault_id": 27, "alarm_source": source}
        for i, source in enumerate(["PA 1", "PA 1", "PA 2"])
    ]
    assert [alarm.source for alarm in run_pipeline(records).alarms] == ["PA 1", "PA 2"]


def test_alarms_appear_in_the_json_report():
    """Other programs get the alarm and where to look first."""
    data = json.loads(json.dumps(_run(oran_fault_id=38, alarm_severity="major").to_dict()))
    assert data["alarms"][0]["alarm"] == "O-RAN 38 VSWR high"
    assert "connector" in data["alarms"][0]["possible_reasons"]

# Author: Rajib Dash
"""Tests for converting TeleLogs questions. All values are made up; only the
layout follows the sample in the TeleLogs paper."""
import json
import subprocess
import sys

import pytest

from ran_rca.api.pipeline import run_pipeline
from ran_rca.evaluation.benchmark import evaluate, load_cases
from ran_rca.evaluation.telelogs import convert_answer, convert_file, convert_question, read_options

OPTIONS = """C1: The serving cell's downtilt angle is too large, causing weak coverage at the far end.
C2: The serving cell's coverage distance exceeds 1 km, resulting in over-shooting.
C3: A neighboring cell provides higher throughput.
C4: Non-colocated co-frequency neighboring cells cause severe overlapping coverage.
C5: Frequent handovers degrade performance.
C6: Neighbor cell and serving cell have the same PCI mod 30, leading to interference.
C7: Test vehicle speed exceeds 40 km/h, impacting user throughput.
C8: Average scheduled RBs are below 160, affecting throughput."""
TOP = "Measurement PCell Neighbor Cell Top Set(Cell Level) Top"
DRIVE = "|".join([
    "Timestamp", "Longitude", "Latitude", "GPS Speed (km/h)", "5G KPI PCell RF Serving PCI",
    "5G KPI PCell RF Serving SS-RSRP [dBm]", "5G KPI PCell RF Serving SS-SINR [dB]",
    "5G KPI PCell Layer2 MAC DL Throughput [Mbps]",
    *(f"{TOP} {k} PCI" for k in (1, 2, 3)), *(f"{TOP} {k} Filtered Tx BRSRP [dBm]" for k in (1, 2, 3)),
    "5G KPI PCell Layer1 DL RB Num (Including 0)",
])
PLAN = (
    "gNodeB ID|Cell ID|Longitude|Latitude|Mechanical Azimuth|Mechanical Downtilt|Digital Tilt|"
    "Digital Azimuth|Beam Scenario|Height|PCI|TxRx Mode|Max Transmit Power|Antenna Model"
)


def _question(rows=None, tilt=(3, 255), **changes):
    """Build a question. Each row overrides the values of a healthy place."""
    lines = [OPTIONS, "", "User plane drive test data as follows:", DRIVE]
    for second, row in enumerate(rows or [changes] * 4):
        v = {"lat": 50.001, "speed": 20, "pci": 100, "rsrp": -80, "sinr": 15, "mbps": 300,
             "near": (211, 322, 433), "strength": (-95, -99, ""), "rbs": 200, **row}
        lines.append("|".join(map(str, [
            f"2025-01-01 10:00:{second:02d}", 10.0, v["lat"], v["speed"], v["pci"], v["rsrp"], v["sinr"],
            v["mbps"], *v["near"], *v["strength"], v["rbs"],
        ])))
    lines += ["Engineering parameters data as follows:", PLAN]
    for site, pci, lat in ((1, 100, 50.0), (1, 211, 50.0), (2, 322, 50.01), (3, 433, 50.02)):
        lines.append(f"000{site}|1|10.0|{lat}|90|{tilt[0]}|{tilt[1]}|0|DEFAULT|25.0|{pci}|32T32R|34.9|X 1")
    return "\n".join(lines)


CASES = {
    "C1": _question(tilt=(15, 12)),
    "C2": _question(lat=50.03),
    "C3": _question([{}, {}, {"pci": 211, "near": (100, 322, 433), "mbps": 900}]),
    "C4": _question(near=(322, 433, 544), strength=(-81, -82, -83)),
    "C5": _question([{"pci": p, "near": (322, 433, "")} for p in (100, 211, 100, 211)]),
    "C6": _question(near=(130, 322, 433)),
    "C7": _question(speed=70),
    "C8": _question(rbs=90),
}


@pytest.mark.parametrize("answer", CASES)
def test_each_cause_is_found_in_a_clear_example(answer):
    """The converted records hold what the matching check needs."""
    label = convert_answer(answer, read_options(CASES[answer]))
    assert run_pipeline(convert_question(CASES[answer])).top_hypothesis.code == label


def test_options_are_matched_by_text_not_by_number():
    """The order of the options is not the same everywhere."""
    swapped = "C1: Test vehicle speed exceeds 40 km/h.\nC2: The downtilt angle is too large."
    assert read_options(swapped) == {1: "M4", 2: "M3"}


def test_details_of_the_serving_cell():
    """255 means 6 degrees, and a neighbor of the same site does not overlap."""
    record = convert_question(_question())[0]
    assert (record["mechanical_downtilt_deg"], record["digital_tilt_deg"]) == (3, 6)
    assert record["vertical_beamwidth_deg"] == 6
    assert record["ue_distance_km"] == pytest.approx(0.111, abs=0.001)
    assert record["neighbor_pcis"] == [211, 322, 433]
    assert record["neighbor_rsrp_dbm"] == [-99]  # 211 shares the site; 433 has no value.
    assert "serving_pci" not in convert_question(_question(mbps=900))[0]


def test_pci_zero_is_a_valid_neighbor():
    """0 is a real cell identity, not a missing value."""
    assert convert_question(_question(near=(0, "", "")))[0]["neighbor_pcis"] == [0]


@pytest.mark.parametrize("answer", ["C9", "", "none", "C1 or C2"])
def test_unknown_answers_are_errors(answer):
    """A wrong label would distort the accuracy."""
    with pytest.raises(ValueError, match="unknown answer"):
        convert_answer(answer, {1: "M3", 2: "M6"})


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"text": "x"}, "the file has"),
        ({"question": "x", "answer": "C1"}, "no answer options"),
        ({"question": "C1: Aliens.", "answer": "C1"}, "unknown answer option"),
        ({"question": OPTIONS, "answer": "C1"}, "expected one drive test table"),
        ({"question": _question().replace("GPS Speed", "Pace"), "answer": "C1"}, "expected one column"),
        ({"question": _question().replace("|X 1", "|X|1"), "answer": "C1"}, "columns instead of"),
    ],
)
def test_unexpected_files_are_errors(tmp_path, item, message):
    """The converter must not guess, because it was written without the data."""
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([item]), encoding="utf-8")
    with pytest.raises(ValueError, match=f"item 1: .*{message}"):
        convert_file(str(path))


def test_script_writes_cases_for_the_evaluation(tmp_path):
    """The whole way from a dataset file to an accuracy."""
    source, target = tmp_path / "test.json", tmp_path / "cases.jsonl"
    items = [{"question": question, "answer": answer} for answer, question in CASES.items()]
    source.write_text("\n".join(map(json.dumps, items)), encoding="utf-8")
    command = [sys.executable, "scripts/convert_telelogs.py", str(source), str(target)]
    assert "Wrote 8 cases" in subprocess.run(command, capture_output=True, text=True, check=True).stdout
    assert evaluate(load_cases(str(target)))["accuracy"] == 1.0
    source.write_text("[1]", encoding="utf-8")
    assert subprocess.run(command, capture_output=True, text=True).stderr.startswith("Error: item 1")

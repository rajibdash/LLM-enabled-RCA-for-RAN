# Author: Rajib Dash
"""Tests for document search, text mentions, total tilt and related incidents."""
import io
import json

import pytest

from ran_rca.api import cli
from ran_rca.api.config import load_config
from ran_rca.api.pipeline import run_incidents, run_pipeline
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.retrieval.documents import KnowledgeDocument, load_folder
from ran_rca.retrieval.retriever import KnowledgeBase


def _record(entity="cell-1", timestamp=0, layer="physical", **fields):
    """Build one record."""
    return {"entity_id": entity, "timestamp": timestamp, "layer": layer, **fields}


def _codes(*records, **options):
    """Return the cause codes found, best first."""
    return [h.code for h in run_pipeline(list(records), **options).ranked_hypotheses]


# Documents


def test_folder_is_split_into_searchable_passages(tmp_path):
    """The relevant part of a long file is found, with its file name."""
    (tmp_path / "sub").mkdir()
    text = "# Handover guide\n\n" + "Mobility text. " * 50 + "\n\n# Tilt limits\n\n" + "Downtilt rule. " * 50
    (tmp_path / "sub" / "guide.md").write_text(text)
    (tmp_path / "image.png").write_bytes(b"\x89")
    documents = load_folder(str(tmp_path))
    assert {d.source for d in documents} == {"sub/guide.md"}
    best = KnowledgeBase(documents).search("downtilts", top_k=1)[0]
    assert "Downtilt rule." in best.text and "Mobility text." not in best.text


def test_search_prefers_rare_words_and_skips_misses():
    """Common words do not outweigh the word that matters."""
    texts = {"a": "the cell and the other cell", "b": "a cell with slow backhaul", "c": "one cell"}
    knowledge = KnowledgeBase([KnowledgeDocument(name, name, text) for name, text in texts.items()])
    assert knowledge.search("the cell backhaul", top_k=1)[0].doc_id == "b"
    assert knowledge.search("zebra") == []


def test_command_lists_related_documents(tmp_path, capsys):
    """Passages from the folder appear in the report."""
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "tilt.txt").write_text("Downtilt limits\nReview coverage loss.")
    evidence = tmp_path / "e.json"
    evidence.write_text(json.dumps([_record(mechanical_downtilt_deg=30)]))
    assert cli.main([str(evidence), "--knowledge", str(folder)]) == 0
    assert "Related documents: Downtilt limits (tilt.txt)" in capsys.readouterr().out


def test_folder_without_text_is_an_error(tmp_path):
    """A wrong folder is reported instead of being ignored."""
    for folder in (tmp_path, tmp_path / "missing"):
        with pytest.raises(ValueError):
            load_folder(str(folder))


# Alarm, log and ticket text


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Ping-pong between two sectors", "M2"),
        ("Users report PRB exhaustion at noon", "M1"),
        ("PCI mod 30 collision suspected", "M5"),
        ("Site is overshooting", "M6"),
        ("Tilt too steep after the swap", "M3"),
        ("Backhaul link degraded", "M8"),
        ("Passengers on a high-speed train", "M4"),
        ("UE keeps bouncing back and forth between cells", "M2"),
        ("Backhaul to the hub site is congested", "M8"),
        ("Neighbour cell looks much stronger here", "M7"),
        ("The cell is heavily overloaded", "M1"),
        ("PCI collision not ruled out", "M5"),
        ("Ping-pong still not resolved", "M2"),
    ],
)
def test_text_alone_suggests_but_never_verifies(text, code):
    """A mention lists the cause, with a low score and a warning."""
    top = run_pipeline([_record(description=text)]).top_hypothesis
    assert (top.code, top.score, top.verified) == (code, 0.1, False)


@pytest.mark.parametrize(
    "text",
    [
        "No sign of PCI collision",
        "Site is not overshooting",
        "Downlink throughput below 600 Mbps threshold",
        "Handover settings exported",
        "Ping-pong was not seen",
        "PCI collision has been ruled out",
        "Backhaul is not congested",
        "Overshooting wasn\u2019t detected",
    ],
)
def test_other_text_is_not_taken_as_a_cause(text):
    """Denials and unrelated words do not count."""
    assert _codes(_record(description=text)) == ["M0"]


def test_own_phrases_from_the_settings_file(tmp_path):
    """Phrases can be added in any language, and denials still count."""
    path = tmp_path / "s.yaml"
    path.write_text("text_phrases: {M2: [täta handovers], M8: [fiber cut]}", encoding="utf-8")
    engine = load_config(str(path)).build_engine()
    assert _codes(_record(description="Kunden ser TÄTA  handovers"), engine=engine) == ["M2"]
    assert _codes(_record(description="No fiber cut found"), engine=engine) == ["M0"]
    assert _codes(_record(description="Fiber cutter ordered"), engine=engine) == ["M0"]


@pytest.mark.parametrize("text", ["{M99: [x]}", "{M2: []}", "{M2: ['']}", "{M2: word}", "[x]", "{M2: [3]}"])
def test_invalid_phrases_are_rejected(tmp_path, text):
    """Mistakes in the phrases are reported."""
    path = tmp_path / "s.yaml"
    path.write_text(f"text_phrases: {text}")
    with pytest.raises(ValueError, match="text_phrases"):
        load_config(str(path))


def test_text_supports_a_measured_cause():
    """With a measurement, the mention becomes supporting evidence."""
    record = _record(layer="rrc", handover_count=5, description="ping-pong seen")
    top = run_pipeline([record]).top_hypothesis
    assert top.verified and 'Mentioned in kpi text: "ping-pong"' in top.supporting_evidence


def test_ordered_path_ignores_text():
    """The paper's path uses measurements only."""
    assert _codes(_record(description="ping-pong"), engine=ReasoningEngine(ordered=True)) == ["M0"]


# Downtilt


@pytest.mark.parametrize(
    ("mechanical", "digital", "fires"),
    [(14, 9, True), (14, 5, False), (14, 255, False), (None, 21, True), (25, None, True)],
)
def test_downtilt_adds_mechanical_and_digital(mechanical, digital, fires):
    """The sum counts, and 255 ("default" in some exports) is not an angle."""
    record = _record(mechanical_downtilt_deg=mechanical, digital_tilt_deg=digital)
    assert (_codes(record) == ["M3"]) is fires


@pytest.mark.parametrize(
    ("distance_km", "width", "fires"),
    [
        (0.0856, None, True),  # The paper's sample: 18.5 degrees down, beam at 25
        (0.050, None, False),  # 29.8 degrees down: below the beam's center
        (0.065, None, True),  # 23.8 degrees down: just above the center
        (0.065, 6, False),  # but within a beam that reaches up to 22 degrees
        (0.0, None, False),  # Directly below the antenna
        (None, 6, True),  # Unknown position: tilt cannot be ruled out
    ],
)
def test_height_shows_whether_the_beam_misses_the_user(distance_km, width, fires):
    """Tilt is no explanation for a user within or below the beam."""
    record = _record(
        mechanical_downtilt_deg=25,
        antenna_height_m=30.1,
        ue_distance_km=distance_km,
        vertical_beamwidth_deg=width,
    )
    assert (_codes(record) == ["M3"]) is fires


def test_tilts_of_different_cells_are_not_added():
    """Combining two cells must not create a steep tilt."""
    cells = [_record("a", mechanical_downtilt_deg=14), _record("b", digital_tilt_deg=9)]
    assert _codes(*cells) == ["M0"]


# Related incidents


def _topology(link):
    """Build a record that says what cell-1 is connected to."""
    return _record("cell-1", type="topology", connected_to=link)


@pytest.mark.parametrize("link", ["link-1", ["cell-9", "link-1"]])
def test_connected_incidents_refer_to_each_other(link):
    """A stated connection and closeness in time link two incidents."""
    results = run_incidents(
        [_topology(link), _record(timestamp=100, x=1), _record("link-1", 500, "transport", x=1)], "x"
    )
    assert [r.related_incidents for r in results] == [["x/link-1"], ["x/cell-1"]]
    assert "Related incidents: x/link-1 (connected)" in results[0].explain()


@pytest.mark.parametrize(("link", "time"), [("cell-9", 500), ("link-1", 90_000)])
def test_unconnected_or_distant_incidents_are_not_linked(link, time):
    """Both a connection and closeness in time are needed."""
    results = run_incidents([_topology(link), _record(timestamp=100, x=1), _record("link-1", time, x=1)], "x")
    assert not any(r.related_incidents for r in results)


# Input formats


@pytest.mark.parametrize("count", [1, 2])
def test_json_lines_from_standard_input(monkeypatch, capsys, count):
    """Records can be piped in, one per line."""
    lines = "\n".join(json.dumps(_record(ue_speed_kmh=90, layer="mac")) for _ in range(count))
    monkeypatch.setattr("sys.stdin", io.StringIO(lines))
    assert cli.main(["-"]) == 0
    assert "candidate M4" in capsys.readouterr().out

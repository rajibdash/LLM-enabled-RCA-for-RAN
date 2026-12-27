# Author: Rajib Dash
"""Tests for reading CSV and 3GPP XML exports."""
import gzip
import json

import pytest

from ran_rca.api import cli
from ran_rca.ingestion.importer import FieldSource, ImportMapping, import_file, load_mapping

EXAMPLES = "configs/import"


def _xml(body, period="2026-01-01T00:15:00+00:00"):
    """Wrap measurement values in the frame that TS 32.435 defines."""
    return (
        '<?xml version="1.0"?><measCollecFile xmlns="http://www.3gpp.org/ftp/specs/archive/'
        '32_series/32.435#measCollec"><measData><managedElement localDn="ManagedElement=1"/>'
        + "".join(f'<measInfo><granPeriod duration="PT900S" endTime="{period}"/>{b}</measInfo>' for b in body)
        + "</measData></measCollecFile>"
    )


# The same cell in two objects, once in each of the two notations.
RADIO = (
    '<measType p="1">RRU.PrbDl</measType><measType p="2">DRB.UEThpDl</measType>'
    '<measValue measObjLdn="GNBDUFunction=1,NRCellDU=5"><r p="1">95</r><r p="2">250000</r></measValue>'
)
MOBILITY = (
    "<measTypes>MM.HoExeInterReq MM.HoExeInterSucc</measTypes>"
    '<measValue measObjLdn="GNBCUCPFunction=1,NRCellCU=5"><measResults>200 180</measResults></measValue>'
)


def _csv_mapping(**changes):
    """Build a mapping for the small tables below."""
    settings = {"fields": {"prb_utilization_pct": FieldSource("Load")}, "entity_column": "Cell"}
    return ImportMapping(**{**settings, **changes})


def test_xml_objects_of_one_cell_are_joined(tmp_path):
    """Counters from the DU and CU end up in one record with the right units."""
    path = tmp_path / "pm.xml"
    path.write_text(_xml([RADIO, MOBILITY]))
    records = import_file(str(path), load_mapping(f"{EXAMPLES}/3gpp-example.yaml"))
    assert records == [
        {
            "source": "3gpp_pm",
            "entity_id": "5",
            "timestamp": "2026-01-01T00:15:00+00:00",
            "prb_utilization_pct": "95",
            "downlink_throughput_mbps": 250.0,
            "handover_failure_pct": 10.0,
            "layer": ["physical", "mac", "rrc"],
        }
    ]


def test_xml_skips_suspect_missing_and_other_values(tmp_path, caplog):
    """Doubtful values, empty results and other objects do not become evidence."""
    path = tmp_path / "pm.xml"
    values = (
        '<measType p="1">RRU.PrbDl</measType>'
        '<measValue measObjLdn="NRCellDU=1"><r p="1">99</r><suspect>true</suspect></measValue>'
        '<measValue measObjLdn="NRCellDU=2"><r p="1"></r></measValue>'
        '<measValue measObjLdn="NRCellDU=3,NRCellRelation=7"><r p="1">50</r></measValue>'
        '<measValue measObjLdn="NRCellDU=4"><r p="1">1</r><r p="2">2</r></measValue>'
        '<measValue measObjLdn="NRCellDU=5"><r p="1">50</r></measValue>'
    )
    path.write_text(_xml([values]))
    records = import_file(str(path), load_mapping(f"{EXAMPLES}/3gpp-example.yaml"))
    assert [item["entity_id"] for item in records] == ["5"]
    assert "suspect" in caplog.text and "do not match" in caplog.text


def test_csv_example_mapping(tmp_path):
    """Local times, separators, shares and rates are converted."""
    path = tmp_path / "export.csv"
    path.write_text(
        "\ufeffCell Name;Time;DL PRB Usage;DL BLER;HO Failures;HO Attempts\n"
        "A1;15.07.2026 14:00;95;0.07;3;60\nA2;15.07.2026 14:00;;0.5;0;0\n",
        encoding="utf-8",
    )
    first, second = import_file(str(path), load_mapping(f"{EXAMPLES}/csv-example.yaml"))
    assert first["timestamp"] == "2026-07-15T14:00:00+02:00"
    assert (first["prb_utilization_pct"], first["dl_bler_pct"], first["handover_failure_pct"]) == ("95", 7, 5)
    # An empty cell and a rate without attempts are left out, not set to zero.
    assert set(second) == {"source", "entity_id", "timestamp", "dl_bler_pct", "layer"}


def test_command_diagnoses_a_compressed_table(tmp_path, capsys):
    """The command reads an export with lines above the header."""
    table = tmp_path / "export.csv.gz"
    table.write_bytes(gzip.compress(b"Report 7\nCell,timestamp,Load\nA1,2026-01-01T00:00,97\n"))
    mapping = tmp_path / "map.yaml"
    mapping.write_text(
        "entity_column: Cell\nskip_lines: 1\nlayer: mac\nfields: {prb_utilization_pct: Load}\n"
    )
    assert cli.main([str(table), "--mapping", str(mapping), "--json"]) == 0
    incident = json.loads(capsys.readouterr().out)["incidents"][0]
    assert incident["hypotheses"][0]["code"] == "R7"


def test_some_missing_columns_are_logged(tmp_path, caplog):
    """A misspelled column is reported, and the others are still used."""
    path = tmp_path / "t.csv"
    path.write_text("Cell,timestamp,Load\nA,2026-01-01,5\n,2026-01-01,6\n")
    fields = {"prb_utilization_pct": FieldSource("Load"), "vswr": FieldSource("Vswr")}
    assert len(import_file(str(path), _csv_mapping(fields=fields))) == 1
    assert "Not in the file: Vswr" in caplog.text and "line 3" in caplog.text


@pytest.mark.parametrize(
    "name, content, changes",
    [
        ("a.csv", "Cell,timestamp\nA,2026-01-01\n", {}),  # No mapped column
        ("b.csv", "Cell,Load\nA,5\n", {}),  # No time
        ("c.csv", "timestamp,Load\n2026-01-01,5\n", {}),  # No cell name
        ("d.csv", "timestamp,Load\n2026-01-01,5\n", {"entity_column": None}),
        ("e.csv", "", {}),
        ("f.xml", "<measCollecFile>", {}),
        ("g.xml", "<measCollecFile/>", {}),
        ("h.csv", b"Cell,timestamp,Load\n\xff\xfe,1,2\n", {}),  # Not UTF-8
        ("i.csv.gz", gzip.compress(b"Cell,timestamp,Load\n" * 99)[:-12], {}),  # Cut off
    ],
)
def test_unusable_files_are_rejected(tmp_path, name, content, changes):
    """A file that cannot be used gives an error, not an empty diagnosis."""
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    with pytest.raises((ValueError, OSError)):
        import_file(str(path), _csv_mapping(**changes))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "fields: {}",
        "fields: {a: 3}",
        "fields: {a: {scale: 2}}",
        "fields: {a: {column: A, scael: 2}}",
        "fields: {a: {column: A, scale: x}}",
        "fields: {a: A}\ntypo: 1",
        "fields: {a: A}\ntimezone: Mars/Base",
        "fields: {a: A}\nentity_pattern: 'no group'",
        "fields: {a: A}\nentity_pattern: '('",
        "fields: [",
    ],
)
def test_bad_mappings_are_rejected(tmp_path, text, capsys):
    """Mistakes in the mapping are shown as a short message."""
    path = tmp_path / "map.yaml"
    path.write_text(text)
    with pytest.raises(SystemExit):
        cli.main(["export.csv", "--mapping", str(path)])
    assert "cannot use mapping file" in capsys.readouterr().err


def test_mapping_needs_a_file():
    """The file type is read from the name, so standard input is not possible."""
    with pytest.raises(SystemExit):
        cli.main(["-", "--mapping", f"{EXAMPLES}/csv-example.yaml"])

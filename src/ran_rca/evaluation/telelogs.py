# Author: Rajib Dash
"""Convert TeleLogs questions into labeled cases.

TeleLogs (https://huggingface.co/datasets/netop/TeleLogs) is a set of simulated
drive tests, each with one known root cause. Access must be requested, so this
converter was written from the sample question in Figure 8 of the TeleLogs
paper (https://arxiv.org/abs/2507.21974) and has not been tried on the data.
It stops with an error at anything it does not recognize.
"""
from __future__ import annotations

import json
import math
import re
from statistics import median
from typing import Any

from ran_rca.common.numbers import to_number

#: Words that identify each answer option. The options are matched by text,
#: because their order differs between publications.
_CAUSES = (
    ("mod 30", "M5"),
    ("downtilt", "M3"),
    ("1 km", "M6"),
    ("non-colocated", "R25"),
    ("frequent handover", "M2"),
    ("handover threshold", "M7"),
    ("higher throughput", "M7"),
    ("speed exceeds", "M4"),
    ("rbs are below", "M1"),
    ("resource blocks", "M1"),
)
#: Throughput below this is the symptom to explain.
SYMPTOM_MBPS = 600.0
#: TeleLogs writes 255 for the default digital tilt, which is 6 degrees.
_DEFAULT_TILT = (255.0, 6.0)
EARTH_RADIUS_KM = 6371.0


def read_options(question: str) -> dict[int, str]:
    """Return this project's cause code for each numbered answer option."""
    options = {}
    for number, text in re.findall(r"^\s*C(\d+)\s*[:.)]\s*(.+)$", question, re.MULTILINE):
        plain = " ".join(text.lower().split())
        code = next((code for words, code in _CAUSES if words in plain), None)
        if code is None:
            raise ValueError(f"unknown answer option C{number}: {text!r}")
        options[int(number)] = code
    if not options:
        raise ValueError("the question lists no answer options such as 'C1: ...'")
    return options


def read_tables(question: str) -> list[list[dict[str, str]]]:
    """Return each table as a list of rows. Columns are separated by ``|``."""
    tables: list[list[dict[str, str]]] = []
    header: list[str] | None = None
    for line in question.splitlines():
        cells = [" ".join(cell.split()) for cell in line.strip().strip("|").split("|")]
        if len(cells) < 5:
            header = None
        elif header is None:
            header = [cell.lower() for cell in cells]
            tables.append([])
        elif len(cells) != len(header):
            raise ValueError(f"a table row has {len(cells)} columns instead of {len(header)}")
        else:
            tables[-1].append(dict(zip(header, cells, strict=True)))
    return tables


def _number(row: dict[str, str], *words: str) -> float | None:
    """Return the number in the column whose name has all these words. A
    missing column is an error; an empty value is not."""
    names = [name for name in row if all(word in name for word in words)]
    if len(names) != 1:
        raise ValueError(f"expected one column with {' + '.join(words)}, found {len(names)}")
    try:
        return to_number(row[names[0]])
    except ValueError:
        return None


def _neighbors(row: dict[str, str]) -> list[tuple[int, float | None]]:
    """Return the PCI and signal strength of each listed neighbor cell."""
    found = []
    for name in row:
        if not (match := re.search(r"\btop (\d+) pci\b", name)):
            continue
        if (pci := _number(row, match.group())) is not None:
            strength = [n for n in row if f"top {match.group(1)} " in n and "rsrp" in n]
            found.append((int(pci), _number(row, strength[0]) if strength else None))
    return found


def _distance_km(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Return the distance between two (latitude, longitude) positions."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*first, *second))
    a = math.sin((lat2 - lat1) / 2) ** 2
    a += math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _position(row: dict[str, str]) -> tuple[float, float] | None:
    """Return (latitude, longitude), if both are known."""
    latitude, longitude = _number(row, "latitude"), _number(row, "longitude")
    return None if latitude is None or longitude is None else (latitude, longitude)


def _beam_width(scenario: str) -> float:
    """Return the vertical beam width in degrees, by the rule in the question."""
    match = re.search(r"\d+", scenario)
    number = int(match.group()) if match else 0
    return 6.0 if number <= 5 else 12.0 if number <= 11 else 25.0


def _nearest(cells: list[dict[str, str]], place: tuple[float, float] | None) -> dict[str, str] | None:
    """Of the cells that share a PCI, the user is most likely in the nearest."""
    known = [(cell, at) for cell in cells if (at := _position(cell))]
    if place is None or not known:
        return cells[0] if len(cells) == 1 else None
    return min(known, key=lambda item: _distance_km(place, item[1]))[0]


def convert_question(question: str) -> list[dict[str, Any]]:
    """Turn the two tables of a question into this project's records.

    Speed, resource blocks and handovers are taken from the whole test.
    Details of the serving cell and its neighbors are only added where the
    throughput is too low, because the other places have no fault to explain.
    """
    tables = read_tables(question)
    drives = [t for t in tables if t and "timestamp" in t[0]]
    plans = [t for t in tables if t and any("downtilt" in name for name in t[0])]
    if len(drives) != 1 or len(plans) != 1:
        raise ValueError("expected one drive test table and one table of engineering parameters")
    cells: dict[int, list[dict[str, str]]] = {}
    for cell in plans[0]:
        pci = next((to_number(cell[name]) for name in cell if name == "pci"), None)
        if pci is not None:
            cells.setdefault(int(pci), []).append(cell)

    served = [(row, _number(row, "serving pci"), _number(row, "dl throughput")) for row in drives[0]]
    speeds: dict[int, list[float]] = {}
    for _, pci, speed in served:
        if pci is not None and speed is not None:
            speeds.setdefault(int(pci), []).append(speed)

    records = []
    handovers, last = 0, None
    for row, serving, throughput in served:
        if serving is not None:
            handovers += last is not None and serving != last
            last = serving
        record: dict[str, Any] = {
            "source": "telelogs",
            "entity_id": "drive-test" if serving is None else f"PCI {int(serving)}",
            "timestamp": row["timestamp"],
            "layer": ["physical", "mac", "rrc"],
            "ue_speed_kmh": _number(row, "speed"),
            "scheduled_rbs": _number(row, "rb num"),
            "handover_count": handovers,
            "downlink_throughput_mbps": throughput,
        }
        if serving is not None and throughput is not None and throughput < SYMPTOM_MBPS:
            record |= _details(row, int(serving), cells, speeds)
        records.append({name: value for name, value in record.items() if value not in (None, [])})
    return records


def _details(
    row: dict[str, str], serving: int, cells: dict[int, list[dict[str, str]]], speeds: dict[int, list[float]]
) -> dict[str, Any]:
    """Return the facts about the serving cell and its neighbors at one place."""
    place, neighbors = _position(row), _neighbors(row)
    details: dict[str, Any] = {
        "serving_pci": serving,
        "serving_ss_rsrp_dbm": _number(row, "serving ss-rsrp"),
        "serving_ss_sinr_db": _number(row, "serving ss-sinr"),
        "neighbor_pcis": [pci for pci, _ in neighbors],
    }
    # The test does not measure a neighbor's speed. What it reached while it
    # was the serving cell itself is the closest estimate.
    reached = [median(speeds[pci]) for pci, _ in neighbors if pci in speeds and pci != serving]
    details["neighbor_throughput_mbps"] = max(reached, default=None)

    cell = _nearest(cells.get(serving, []), place)
    site = cell.get("gnodeb id") if cell else None
    # Only cells of other sites count as overlapping, as in the answer option.
    details["neighbor_rsrp_dbm"] = [
        strength
        for pci, strength in neighbors
        if strength is not None
        and ((other := _nearest(cells.get(pci, []), place)) is None or other.get("gnodeb id") != site)
    ]
    if cell is None:
        return details
    digital = _number(cell, "digital tilt")
    details |= {
        "serving_gnodeb_id": site,
        "mechanical_downtilt_deg": _number(cell, "mechanical downtilt"),
        "digital_tilt_deg": _DEFAULT_TILT[1] if digital == _DEFAULT_TILT[0] else digital,
        "antenna_height_m": _number(cell, "height"),
        "vertical_beamwidth_deg": _beam_width(cell.get("beam scenario", "")),
    }
    if place and (at := _position(cell)):
        details["ue_distance_km"] = round(_distance_km(place, at), 4)
    return details


def convert_answer(answer: Any, options: dict[int, str]) -> str:
    """Return the cause code for an answer such as ``C3`` or ``3``."""
    match = re.fullmatch(r"(?:\\boxed\{)?\s*C?(\d+)\s*\}?", str(answer).strip())
    if not match or int(match.group(1)) not in options:
        raise ValueError(f"unknown answer {answer!r}")
    return options[int(match.group(1))]


def convert_file(
    path: str, question_key: str = "question", answer_key: str = "answer"
) -> list[dict[str, Any]]:
    """Read a TeleLogs file, a JSON list or JSON Lines, and return cases for
    ``rca-evaluate``. Raises ``ValueError`` naming the first bad item."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    try:
        items = json.loads(text)
        items = items if isinstance(items, list) else [items]
    except ValueError:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    cases = []
    for number, item in enumerate(items, start=1):
        try:
            if missing := {question_key, answer_key} - set(item):
                raise ValueError(f"no field {sorted(missing)}; the file has {sorted(item)}")
            question = str(item[question_key])
            label = convert_answer(item[answer_key], read_options(question))
            cases.append({"id": f"telelogs-{number}", "label": label, "records": convert_question(question)})
        except (ValueError, TypeError) as exc:
            raise ValueError(f"item {number}: {exc}") from exc
    return cases

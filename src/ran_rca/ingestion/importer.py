# Author: Rajib Dash
"""Read performance data exported by other systems.

Two file types are supported: tables (CSV), and the XML measurement files
that 3GPP defines in TS 32.435. Every vendor names its counters differently,
so a mapping file says which column or counter fills which of this project's
fields. See ``configs/import/`` for examples.
"""
from __future__ import annotations

import csv
import gzip
import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from datetime import datetime
from itertools import islice
from typing import IO, Any
from zoneinfo import ZoneInfo

from ran_rca.common.numbers import to_number

logger = logging.getLogger(__name__)


@dataclass
class FieldSource:
    """Where one field comes from: column / divide_by * scale + offset."""

    column: str
    divide_by: str | None = None
    scale: float = 1.0
    offset: float = 0.0

    def read(self, row: dict[str, Any]) -> Any:
        """Return the converted value, or ``None`` if it cannot be worked out."""
        value = row.get(self.column)
        if value is None or not str(value).strip():
            return None
        if self.divide_by is None and self.scale == 1 and self.offset == 0:
            return value  # Text, such as "true", is passed on unchanged.
        try:
            number = to_number(value)
            if self.divide_by is not None:
                number /= to_number(row.get(self.divide_by) or 0)
        except (TypeError, ValueError, ZeroDivisionError):
            # For example no handover attempts, so there is no failure rate.
            return None
        # Rounded to remove artifacts such as 7.000000000000001.
        return round(number * self.scale + self.offset, 9)


@dataclass
class ImportMapping:
    """How to turn the rows of an export into this project's records."""

    fields: dict[str, FieldSource]
    #: Column with the cell name. XML files use the measured object instead.
    entity_column: str | None = None
    #: One name for the whole file, if it has no such column.
    entity_id: str | None = None
    #: Pattern whose first group is the cell name. Other objects are left out.
    entity_pattern: str | None = None
    timestamp_column: str = "timestamp"
    #: Such as "%d.%m.%Y %H:%M"; not needed for ISO 8601.
    timestamp_format: str | None = None
    #: Zone of times that do not state one, such as "Europe/Berlin".
    timezone: str = "UTC"
    layer: Any = None
    source: str = "import"
    delimiter: str = ","
    #: Lines above the header.
    skip_lines: int = 0

    def __post_init__(self) -> None:
        """Reject settings that could only fail later, row by row."""
        if not self.fields:
            raise ValueError("'fields' must name at least one field")
        if self.entity_pattern is not None and re.compile(self.entity_pattern).groups < 1:
            raise ValueError("'entity_pattern' needs a group in parentheses")
        ZoneInfo(self.timezone)


def _field_source(name: str, value: Any) -> FieldSource:
    """Read one entry of ``fields``: a column name, or a set of options."""
    options = {"column": value} if isinstance(value, str) else value
    if not isinstance(options, dict) or not isinstance(options.get("column"), str):
        raise ValueError(f"'fields.{name}' must be a column name or have a 'column'")
    if unknown := set(options) - {item.name for item in fields(FieldSource)}:
        raise ValueError(f"unknown option in 'fields.{name}': {', '.join(sorted(map(str, unknown)))}")
    for key in ("scale", "offset"):
        number = options.get(key, 0)
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError(f"'fields.{name}.{key}' must be a number")
    return FieldSource(**options)


def load_mapping(path: str) -> ImportMapping:
    """Read a mapping file. Raises ``ValueError`` if it is invalid."""
    import yaml

    with open(path, encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"not valid YAML: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("fields"), dict):
        raise ValueError("the mapping needs a 'fields' section")
    if unknown := set(data) - {item.name for item in fields(ImportMapping)}:
        raise ValueError(f"unknown setting: {', '.join(sorted(map(str, unknown)))}")
    data["fields"] = {str(name): _field_source(name, value) for name, value in data["fields"].items()}
    try:
        return ImportMapping(**data)
    except (KeyError, OSError, re.error, TypeError) as exc:  # KeyError: unknown time zone.
        raise ValueError(f"invalid mapping: {exc}") from exc


def _open(path: str) -> IO[bytes]:
    """Open a file that may be compressed with gzip."""
    return gzip.open(path) if path.endswith(".gz") else open(path, "rb")  # type: ignore[return-value]


def _time(value: Any, mapping: ImportMapping) -> str:
    """Convert a time to ISO 8601. Bad times are left for ingestion to report."""
    text = str(value or "").strip()
    try:
        if mapping.timestamp_format:
            parsed = datetime.strptime(text, mapping.timestamp_format)
        else:
            parsed = datetime.fromisoformat(text)
    except ValueError:
        return text
    if parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=ZoneInfo(mapping.timezone))
    return parsed.isoformat()


def _record(row: dict[str, Any], entity: str, time: Any, mapping: ImportMapping) -> dict[str, Any] | None:
    """Build one record, or ``None`` if the object or its values are not wanted."""
    if mapping.entity_pattern:
        match = re.search(mapping.entity_pattern, entity)
        if not match or not match[1]:
            return None
        entity = match[1]
    values = {name: item.read(row) for name, item in mapping.fields.items()}
    values = {name: value for name, value in values.items() if value is not None}
    if not values:
        return None
    record = {"source": mapping.source, "entity_id": entity, "timestamp": _time(time, mapping), **values}
    if mapping.layer is not None:
        record["layer"] = mapping.layer
    return record


def _check_names(found: set[str], mapping: ImportMapping) -> None:
    """Warn about names that the file does not contain; fail if none is there."""
    wanted = {item.column for item in mapping.fields.values()}
    missing = wanted - found
    if missing == wanted:
        raise ValueError(f"the file has none of the mapped columns: {', '.join(sorted(wanted))}")
    if missing:
        logger.warning("Not in the file: %s", ", ".join(sorted(missing)))


def read_csv(path: str, mapping: ImportMapping) -> list[dict[str, Any]]:
    """Read a table with a header line."""
    records = []
    with _open(path) as raw:
        lines = (line.decode("utf-8-sig" if i == 0 else "utf-8") for i, line in enumerate(raw))
        reader = csv.DictReader(islice(lines, mapping.skip_lines, None), delimiter=mapping.delimiter)
        names = set(reader.fieldnames or [])
        _check_names(names, mapping)
        needed = {mapping.timestamp_column}
        if mapping.entity_id is None:
            if mapping.entity_column is None:
                raise ValueError("the mapping needs 'entity_column' or 'entity_id'")
            needed.add(mapping.entity_column)
        if absent := needed - names:
            raise ValueError(f"the file has no column {', '.join(sorted(absent))}")
        for row in reader:
            entity = mapping.entity_id or str(row.get(str(mapping.entity_column)) or "").strip()
            if not entity:
                logger.warning("Skipping line %d without a cell name", mapping.skip_lines + reader.line_num)
            elif record := _record(row, entity, row.get(mapping.timestamp_column), mapping):
                records.append(record)
    return records


def _measurements(stream: IO[bytes]) -> Iterator[tuple[str, str, dict[str, str]]]:
    """Yield the object, end time and counters of each measured value.

    Counter names are either in one ``measTypes`` list with the results in
    the same order, or in numbered ``measType`` elements.
    """
    names: dict[str, str] = {}
    end = ""
    for event, element in ET.iterparse(stream, events=("start", "end")):
        # The namespace differs between versions, so it is ignored.
        tag = element.tag.rpartition("}")[2]
        if event == "start":
            if tag == "measInfo":
                names, end = {}, ""
            continue
        if tag == "granPeriod":
            end = element.get("endTime", "")
        elif tag == "measType":
            names[element.get("p", "")] = (element.text or "").strip()
        elif tag == "measTypes":
            names = {str(i): name for i, name in enumerate((element.text or "").split(), start=1)}
        elif tag == "measValue":
            results: dict[str, str] = {}
            suspect = False
            for child in element:
                kind, text = child.tag.rpartition("}")[2], (child.text or "").strip()
                if kind == "measResults":
                    results = {str(i): value for i, value in enumerate(text.split(), start=1)}
                elif kind == "r":
                    results[child.get("p", "")] = text
                elif kind == "suspect":
                    suspect = text.lower() in ("true", "1")
            name = element.get("measObjLdn", "")
            if suspect:
                logger.warning("Skipping values of %s that the file marks as suspect", name)
            elif len(results) > len(names):
                logger.warning("Skipping values of %s that do not match the counter names", name)
            else:
                yield name, end, {names[p]: value for p, value in results.items() if p in names}
        elif tag == "measInfo":
            element.clear()  # Keeps memory use low for large files.


def read_3gpp_xml(path: str, mapping: ImportMapping) -> list[dict[str, Any]]:
    """Read a 3GPP measurement file (TS 32.435).

    Counters of one cell and period can be spread over several objects, such
    as ``NRCellDU`` and ``NRCellCU``, and are joined into one record.
    """
    rows: dict[tuple[str, str], dict[str, str]] = {}
    seen: set[str] = set()
    with _open(path) as stream:
        try:
            for name, end, counters in _measurements(stream):
                seen.update(counters)
                if mapping.entity_pattern:
                    match = re.search(mapping.entity_pattern, name)
                    if not match or not match[1]:
                        continue
                    name = match[1]
                row = rows.setdefault((mapping.entity_id or name, end), {})
                for counter, value in counters.items():
                    if row.setdefault(counter, value) != value:
                        logger.warning("Several values of %s for %s; using the first", counter, name)
        except ET.ParseError as exc:
            raise ValueError(f"not valid XML: {exc}") from exc
    _check_names(seen, mapping)
    # The names are already extracted, so the pattern must not run again.
    plain = replace(mapping, entity_pattern=None)
    records = (_record(row, entity, end, plain) for (entity, end), row in rows.items())
    return [record for record in records if record]


def import_file(path: str, mapping: ImportMapping) -> list[dict[str, Any]]:
    """Read an export as records. Files ending in .xml or .xml.gz are read as
    3GPP measurement files, all others as tables."""
    is_xml = path.lower().removesuffix(".gz").endswith(".xml")
    try:
        return read_3gpp_xml(path, mapping) if is_xml else read_csv(path, mapping)
    except (csv.Error, EOFError) as exc:  # EOFError: a cut-off gzip file.
        raise ValueError(str(exc)) from exc

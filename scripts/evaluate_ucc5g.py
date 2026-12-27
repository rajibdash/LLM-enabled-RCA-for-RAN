# Author: Rajib Dash
"""Run the checks on measurements from a commercial 5G network.

The dataset "Beyond Throughput, The Next Generation" of University College Cork
(https://github.com/uccmisl/5Gdataset, GPL-3.0) was recorded with a phone in the
network of an Irish operator. It has no fault labels. This script therefore
compares slow and fast minutes: a check that finds real problems should fire
more often in slow ones.

    python scripts/evaluate_ucc5g.py FOLDER --download

Only file downloads are used, because they take all the speed they can get.
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, median
from typing import Any

from ran_rca.api.pipeline import run_pipeline

# A fixed revision, so that everyone measures the same data.
REVISION = "306d92eba81cb4f1195d8b8eba625666a02a10ec"
URL = f"https://raw.githubusercontent.com/uccmisl/5Gdataset/{REVISION}/5G-production-dataset.zip"
#: Fewer records in a minute are too few to judge.
MIN_RECORDS = 30
COLUMNS = {
    "ue_speed_kmh": "Speed",
    "serving_ss_rsrp_dbm": "RSRP",
    "serving_ss_sinr_db": "SNR",
    "cqi": "CQI",
}


def read_minutes(archive: Path) -> list[tuple[str, float, list[dict[str, Any]]]]:
    """Return the recording, average speed in Mbps and records of each minute."""
    minutes = []
    with zipfile.ZipFile(archive) as files:
        for name in sorted(files.namelist()):
            if "/Download/" not in name or not name.endswith(".csv") or name.startswith("__MACOSX"):
                continue
            parts: dict[datetime, list[dict[str, str]]] = defaultdict(list)
            for row in csv.DictReader(io.StringIO(files.read(name).decode("utf-8", errors="replace"))):
                if row["NetworkMode"] == "5G" and row["State"] == "D":
                    time = datetime.strptime(row["Timestamp"], "%Y.%m.%d_%H.%M.%S")
                    parts[time.replace(second=0)].append(row | {"time": time.isoformat()})
            for rows in parts.values():
                if len(rows) >= MIN_RECORDS:
                    speed = fmean(float(row["DL_bitrate"]) for row in rows) / 1000
                    minutes.append((name, speed, to_records(rows)))
    return minutes


def to_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Convert the rows of one minute to this project's fields."""
    records, handovers, last = [], 0, rows[0]["RAWCELLID"]
    for row in rows:
        handovers += row["RAWCELLID"] != last
        last = row["RAWCELLID"]
        record: dict[str, Any] = {
            "entity_id": "phone", "timestamp": row["time"], "layer": ["physical", "mac", "rrc"],
            "handover_count": handovers,
        }
        record |= {field: row[column] for field, column in COLUMNS.items() if row[column] != "-"}
        records.append(record)
    return records


def main() -> None:
    """Print how often each check fires in slow and in fast minutes."""
    parser = argparse.ArgumentParser(description="Run the checks on a commercial 5G network's data.")
    parser.add_argument("folder", type=Path, help="folder for the dataset")
    parser.add_argument("--download", action="store_true", help="download the dataset first (2 MB)")
    args = parser.parse_args()
    archive = args.folder / "5G-production-dataset.zip"
    if args.download and not archive.exists():
        args.folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive)
    logging.disable(logging.WARNING)

    minutes = read_minutes(archive)
    names = sorted({name for name, _, _ in minutes})
    print(f"{len(minutes)} minutes of 5G downloads in {len(names)} recordings")
    # Two halves show whether a difference is stable or only chance.
    for half in (0, 1):
        part = [item for item in minutes if names.index(item[0]) % 2 == half]
        middle = median(speed for _, speed, _ in part)
        print(f"\nHalf {half + 1}: {len(part)} minutes, median {middle:.0f} Mbps")
        counts = {True: Counter[str](), False: Counter[str]()}
        sizes = Counter(speed < middle for _, speed, _ in part)
        for _, speed, records in part:
            result = run_pipeline(records)
            fired = {h.code for h in result.ranked_hypotheses}
            counts[speed < middle].update(fired)
        for code in sorted(counts[True] | counts[False]):
            slow, fast = (100 * counts[key][code] / sizes[key] for key in (True, False))
            print(f"  {code}: {slow:.0f}% of slow minutes, {fast:.0f}% of fast ones")


if __name__ == "__main__":
    main()

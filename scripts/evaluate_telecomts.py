# Author: Rajib Dash
"""Run the checks on real measurements from the TelecomTS dataset.

TelecomTS (https://huggingface.co/datasets/AliMaatouk/TelecomTS, MIT license)
was recorded on a 5G testbed. It has no cause codes, so this script does not
compute an accuracy. It shows which causes the pipeline reports for periods
that were normal, congested, jammed, or recorded in motion.

    python scripts/evaluate_telecomts.py FOLDER --download
    python scripts/evaluate_telecomts.py FOLDER --download --synthetic

The download is about 140 MB. With ``--synthetic``, about 45 MB of samples are
used instead, in which the authors edited artificial faults into part of a
normal recording. The checks run on the edited part and on the rest, because
only a difference between the two can be due to the fault.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

from ran_rca.api.pipeline import run_pipeline
from ran_rca.ingestion.importer import import_file, load_mapping

# A fixed revision, so that everyone measures the same data.
REVISION = "1b3a88a440f4922edfcd1e230e42c003c0e13bdf"
URL = f"https://huggingface.co/datasets/AliMaatouk/TelecomTS/resolve/{REVISION}/"
MAPPING = Path(__file__).parent.parent / "configs" / "import" / "telecomts.yaml"
APPS = ("File", "Twitch", "YouTube")
#: Records per case, as in the dataset's own samples: 12.8 seconds.
WINDOW = 128
#: Fewer records of a sample, one second, are too short to judge.
MIN_RECORDS = 10
#: A sudden change this close to the start or end of a fault marks the fault.
EDGE = 5


def scenarios() -> dict[str, str]:
    """Return the condition of each recording, by its path in the dataset."""
    folders = {"normal/mobile": "Moving user", "anomalous/jammer": "Jammer"}
    for zone in "ABC":
        folders[f"normal/stationary/Zone_{zone}/no_congestion"] = f"Normal, zone {zone}"
        folders[f"normal/stationary/Zone_{zone}/congestion"] = f"Congested, zone {zone}"
    return {f"{folder}/{app}/raw/metrics.csv": name for folder, name in folders.items() for app in APPS}


def synthetic_files() -> list[str]:
    """Return the files with artificial faults, by their path in the dataset."""
    return [
        f"anomalous/synthetic/Zone_{zone}/{app}/processed/chunked.jsonl" for zone in "ABC" for app in APPS
    ]


def download(root: Path, names: Iterable[str]) -> None:
    """Fetch the recordings that are not there yet."""

    def fetch(name: str) -> None:
        """Save one file; an interrupted download leaves only a .part file."""
        target = root / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(".part")
            # Not urllib: Python on macOS often lacks the certificates it needs.
            subprocess.run(["curl", "-fsSL", "-o", str(part), URL + name], check=True)
            part.rename(target)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, names))


def diagnose(root: Path, name: str, condition: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return the condition and the causes found for each period of a file."""
    logging.disable(logging.WARNING)
    path = root / name
    records = import_file(str(path), load_mapping(str(MAPPING)))
    jammed = [False] * len(records)
    if condition == "Jammer":
        # The jammer was switched on and off during the recording.
        with open(path, encoding="utf-8") as handle:
            jammed = [row["Jamming"] == "1" for row in csv.DictReader(handle)]
    if len(jammed) != len(records):
        raise ValueError(f"{name}: some rows could not be read")
    found = []
    for start in range(0, len(records) - WINDOW + 1, WINDOW):
        part = slice(start, start + WINDOW)
        label = condition
        if condition == "Jammer":
            label += " on" if any(jammed[part]) else " off"
        result = run_pipeline(records[part])
        codes = sorted(item.code for item in result.ranked_hypotheses)
        found.append((label, (*codes, *(["sudden change"] if result.changes else []))))
    return found


def diagnose_synthetic(root: Path, name: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return the fault and the causes found during it and in the rest of each
    sample, for samples in which both parts are long enough."""
    logging.disable(logging.WARNING)
    mapping = load_mapping(str(MAPPING))
    found = []
    with open(root / name, encoding="utf-8") as handle:
        for line in handle:
            sample = json.loads(line)
            values, fault = sample["KPIs"], sample["anomalies"]
            records = [
                {
                    "entity_id": mapping.entity_id,
                    "timestamp": number / sample["sampling_rate"],
                    "layer": mapping.layer,
                    **{key: item.read({item.column: values[item.column][number]})
                       for key, item in mapping.fields.items()},
                }
                for number in range(len(values["RSRP"]))
            ]
            start, end = fault["anomaly_duration"]["start"], fault["anomaly_duration"]["end"] + 1
            whole = run_pipeline(records).changes
            places = [round(change.timestamp.timestamp() * sample["sampling_rate"]) for change in whole]
            at_edge = any(min(abs(place - start), abs(place - end)) <= EDGE for place in places)
            zone = name.split("/")[2]
            found.append((
                f"{fault['type']}, whole, {zone}",
                (*(["sudden change"] if whole else []), *(["at the fault's edge"] if at_edge else [])),
            ))
            parts = {"during": records[start:end], "rest": records[:start] + records[end:]}
            if min(map(len, parts.values())) < MIN_RECORDS:
                continue
            for part, items in parts.items():
                codes = tuple(sorted(item.code for item in run_pipeline(items).ranked_hypotheses))
                found.append((f"{fault['type']}, {part}", codes))
    return found


def main() -> None:
    """Print how often each cause was found in each condition."""
    parser = argparse.ArgumentParser(description="Run the checks on the TelecomTS dataset.")
    parser.add_argument("folder", type=Path, help="Where the dataset is, or should be saved.")
    parser.add_argument("--download", action="store_true", help="Download missing files first.")
    parser.add_argument("--synthetic", action="store_true", help="Use the artificial faults instead.")
    args = parser.parse_args()
    names = scenarios()
    if args.download:
        download(args.folder, synthetic_files() if args.synthetic else names)

    totals: Counter[str] = Counter()
    causes: dict[str, Counter[str]] = defaultdict(Counter)
    with ProcessPoolExecutor(3) as pool:
        if args.synthetic:
            results = pool.map(diagnose_synthetic, repeat(args.folder), synthetic_files())
        else:
            results = pool.map(diagnose, repeat(args.folder), names, names.values())
        for found in results:
            for label, codes in found:
                totals[label] += 1
                causes[label].update(codes)
    for label in sorted(totals):
        parts = ", ".join(f"{code} {count}" for code, count in sorted(causes[label].items()))
        print(f"{label}: {totals[label]} periods; {parts}")


if __name__ == "__main__":
    main()

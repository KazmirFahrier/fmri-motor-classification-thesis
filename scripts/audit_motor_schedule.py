#!/usr/bin/env python3
"""Audit the published ds004044 schedule without downloading imaging data."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request


SUBJECTS = [f"sub-{n:02d}" for n in (
    list(range(1, 15)) + [16, 17, 18] + list(range(20, 28)) + list(range(29, 40))
    + list(range(42, 64)) + [65, 66, 67, 68]
)]
CLASSES = {"Left leg movements": 0, "Right leg movements": 1,
           "Forearm movements": 2, "Upper arm movements": 3}
SET_A = {"Toe movements", "Left leg movements", "Forearm movements",
         "Wrist movements", "Eye movements", "Lip movements"}
SET_B = {"Ankle movements", "Right leg movements", "Upper arm movements",
         "Finger movements", "Jaw movements", "Tongue movements"}
SOURCE = "https://raw.githubusercontent.com/OpenNeuroDatasets/ds004044/2.0.3"


def validate_rows(rows: list[dict], subject: str, run: int) -> list[dict]:
    if len(rows) != 29:
        raise ValueError(f"{subject}/{run}: expected 29 blocks")
    for position, row in enumerate(rows):
        if float(row["onset"]) != position * 16 or float(row["duration"]) != 16:
            raise ValueError(f"{subject}/{run}: unexpected timing")
        if (row["trial_type"] == "Rest") != (position % 7 == 0):
            raise ValueError(f"{subject}/{run}: unexpected rest schedule")
    sets = [[row["trial_type"] for row in rows[7*s+1:7*s+7]] for s in range(4)]
    if {frozenset(sets[0]), frozenset(sets[1])} != {frozenset(SET_A), frozenset(SET_B)}:
        raise ValueError(f"{subject}/{run}: unexpected condition sets")
    if sets[3] != sets[0][::-1] or sets[2] != sets[1][::-1]:
        raise ValueError(f"{subject}/{run}: mirrored repetitions not confirmed")
    return [{"subject_id": subject, "run_id": run,
             "event_start": int(float(row["onset"]) / 2),
             "class_id": CLASSES[row["trial_type"]]}
            for row in rows if row["trial_type"] in CLASSES]


def fetch_run(item: tuple[str, int], cache: Path) -> dict:
    subject, run = item
    name = f"{subject}_ses-1_task-motor_run-{run:02d}_events.tsv"
    path = cache / name
    url = f"{SOURCE}/{subject}/ses-1/func/{name}"
    if not path.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    content = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    else:
        content = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(content.decode()), delimiter="\t"))
    records = validate_rows(rows, subject, run)
    if not path.exists():
        path.write_bytes(content)
    return {"filename": name, "source": url, "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(), "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    items = [(subject, run) for subject in SUBJECTS for run in range(1, 7)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        runs = list(pool.map(lambda item: fetch_run(item, args.cache), items))
    records = [record for run in runs for record in run.pop("records")]
    payload = {
        "dataset": "ds004044", "version": "2.0.3",
        "status": "all_published_event_schedules_verified",
        "subject_count": len(SUBJECTS), "run_count": len(runs),
        "four_class_event_count": len(records),
        "mirrored_runs": len(runs),
        "mirror_onset_sum_tr": 224,
        "conditional_label_pairs": [[0, 2], [1, 3]],
        "conclusion": "Unrestricted within run event shuffling breaks set membership and mirrored repetitions.",
        "sources": runs, "four_class_records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Verified {len(SUBJECTS)} subjects, {len(runs)} mirrored runs, {len(records)} selected events")


if __name__ == "__main__":
    main()

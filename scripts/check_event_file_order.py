#!/usr/bin/env python3
"""Check whether each ds004044 participant's event files match their scans.

  python scripts/check_event_file_order.py
      Reads the committed schedule audit. Most participants' six event files come from
      one shared list of block orders, taken one after another. The script reports
      participants whose file 6 holds the order that comes just before their file 1.
      It cannot check sub-11 to sub-14 or the last three files of sub-24, because
      nobody else has their orders. The check on the scans does not need shared orders.

  python scripts/check_event_file_order.py --scans sub-42
      Downloads that participant's six denoised scans (about 2.2 GB, one at a time, not
      kept) and their event files. Scores all 720 ways to pair six scans with six event
      files by how well equal movements agree between scans. Uses no classifier.

For sub-42 and sub-52 both checks point to the same pairing: scans 1 to 6 belong with
event files 6, 1, 2, 3, 4, 5. See docs/KNOWN_ISSUES.md. Published results use the event
files as released.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import io
import itertools
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
SCHEDULE = ROOT / "findings_2026-08-18_interpretation/experiments/motor_schedule_audit.raw.json"
BUCKET = "https://s3.amazonaws.com/openneuro.org/ds004044"
RUNS = range(1, 7)
# Event file that belongs to scans 1 to 6. Everyone else keeps the released order.
EVENT_FILE_FOR_SCAN = {"sub-42": (6, 1, 2, 3, 4, 5), "sub-52": (6, 1, 2, 3, 4, 5)}


def block_orders(records: list[dict]) -> dict[tuple[str, int], tuple]:
    orders = defaultdict(list)
    for r in sorted(records, key=lambda r: (r["subject_id"], r["run_id"], r["event_start"])):
        orders[r["subject_id"], r["run_id"]].append((r["event_start"], r["class_id"]))
    return {key: tuple(value) for key, value in orders.items()}


def wrapped_participants(records: list[dict], minimum_others: int = 2) -> dict[str, list[str]]:
    """Participants whose file 6 order directly precedes their file 1 order in others."""
    orders = block_orders(records)
    people = sorted({person for person, _ in orders})
    follows = defaultdict(set)
    for person in people:
        for run in range(1, 6):
            follows[orders[person, run], orders[person, run + 1]].add(person)
    found = {}
    for person in people:
        others = follows[orders[person, 6], orders[person, 1]] - {person}
        # One match alone could come from another shifted participant.
        if len(others) >= minimum_others:
            found[person] = sorted(others)
    return found


def corrected_records(records: list[dict]) -> list[dict]:
    """Attach each event to the scan its file belongs to.

    Block positions differ between runs, so event windows must be extracted again from
    the scans. Swapping labels on features that were already extracted is not enough.
    """
    output = []
    for record in records:
        files = EVENT_FILE_FOR_SCAN.get(record["subject_id"], tuple(RUNS))
        output.append(dict(record, run_id=files.index(record["run_id"]) + 1))
    return sorted(output, key=lambda r: (r["subject_id"], r["run_id"], r["event_start"]))


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=600) as response:
        return response.read()


def rank_pairings(person: str) -> list[tuple[float, tuple[int, ...]]]:
    """Score every pairing of scans and event files, best first."""
    import nibabel as nib
    import numpy as np
    from scipy.ndimage import gaussian_filter, zoom

    maps, labels = [], []
    for run in RUNS:
        name = f"{person}_ses-1_task-motor_run-{run:02d}_events.tsv"
        rows = csv.DictReader(io.StringIO(fetch(f"{BUCKET}/{person}/ses-1/func/{name}").decode()),
                              delimiter="\t")
        # The bucket's current files use number codes, with 0 for rest.
        events = [(float(r["onset"]), r["trial_type"]) for r in rows
                  if r["trial_type"] not in ("0", "Rest")]
        print(f"{person} scan {run}: downloading", flush=True)
        name = f"{person}_ses-1_task-motor_run-{run}_space-T1w_desc-preproc_bold_denoised.nii.gz"
        content = gzip.decompress(fetch(f"{BUCKET}/derivatives/fmriprep/{person}/{name}"))
        scan = np.asanyarray(nib.Nifti1Image.from_bytes(content).dataobj, dtype=np.float32)
        features = []
        for onset, _ in events:
            start = int(onset / 2) + 3
            mean = scan[..., start:start + 8].mean(-1)
            small = zoom(gaussian_filter(mean, 1.4), [24 / n for n in mean.shape], order=1)
            features.append(((small - small.mean()) / small.std()).ravel())
        x = np.array(features, dtype=np.float64)
        x -= x.mean(0)
        time = np.array([onset for onset, _ in events])
        time = (time - time.mean()) / np.linalg.norm(time - time.mean())
        x -= np.outer(time, time @ x)
        x -= x.mean(1, keepdims=True)
        maps.append(x / np.linalg.norm(x, axis=1, keepdims=True))
        labels.append(np.array([movement for _, movement in events]))

    pairings = list(itertools.permutations(range(6)))
    totals = np.zeros(len(pairings))
    for i, j in itertools.combinations(range(6), 2):
        similarity = maps[i] @ maps[j].T
        agreement = {}
        for a, b in itertools.permutations(range(6), 2):
            same = labels[a][:, None] == labels[b][None]
            agreement[a, b] = similarity[same].mean() - similarity[~same].mean()
        totals += [agreement[p[i], p[j]] for p in pairings]
    scored = [(float(total) / 15, tuple(k + 1 for k in p)) for total, p in zip(totals, pairings)]
    return sorted(scored, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scans", metavar="SUBJECT", help="compare pairings on the scans")
    args = parser.parse_args()
    if args.scans is None:
        records = json.loads(SCHEDULE.read_text())["four_class_records"]
        for person, others in wrapped_participants(records).items():
            print(f"{person}: file 6 comes just before file 1 in {len(others)} other "
                  f"participants ({', '.join(others)})")
        return
    ranked = rank_pairings(args.scans)
    released = next(k for k, (_, p) in enumerate(ranked) if p == tuple(RUNS))
    print(f"best pairing: scans 1 to 6 with files {ranked[0][1]}, score {ranked[0][0]:.3f}")
    print(f"second best: {ranked[1][1]}, score {ranked[1][0]:.3f}")
    print(f"released pairing: rank {released + 1} of {len(ranked)}, score {ranked[released][0]:.3f}")


if __name__ == "__main__":
    main()

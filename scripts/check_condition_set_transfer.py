#!/usr/bin/env python3
"""Compare every reported cross contrast transfer with the two condition sets.

Each half run shows six movements from set A and then six from set B, or the reverse.
A classifier trained on a pair that is split across the sets can learn which set a block
belongs to. If so, transfer should be above 0.5 when both pairs list the sets in the
same order, and below 0.5 when one of them is reversed.
"""
import json
from pathlib import Path

from audit_motor_schedule import SET_A, SET_B


RESULTS = (Path(__file__).resolve().parents[1]
           / "findings_2026-08-17_twelve_class/experiments/somatotopic_transfer.results.json")


def compare(results: dict) -> list[tuple[str, float, bool]]:
    """Return each transfer, its mean accuracy, and whether the sets predict above 0.5."""
    first_in_a = {}
    for name, pair in results["contrast_definition"].items():
        low, high = (f"{pair[key]} movements" for key in ("class0", "class1"))
        if {low, high} <= SET_A or {low, high} <= SET_B:
            raise ValueError(f"{name}: both movements are in one set")
        first_in_a[name] = low in SET_A
    rows = []
    for name, transfer in results["transfer"].items():
        source, target = name.split("->")
        rows.append((name, transfer["mean"], first_in_a[source] == first_in_a[target]))
    return rows


def main() -> None:
    rows = compare(json.loads(RESULTS.read_text()))
    for name, mean, above in sorted(rows, key=lambda row: row[1]):
        print(f"{name:36s} {mean:.4f}  sets predict {'above' if above else 'below'} 0.5")
    matches = sum((mean > 0.5) == above for _, mean, above in rows)
    print(f"The condition sets predict the direction of {matches} of {len(rows)} transfers")


if __name__ == "__main__":
    main()

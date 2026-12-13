"""Conditional label randomization preserving the ds004044 acquisition design.

Condition on the selected event slots and condition set membership. Within each
subject and run, exchange the two selected labels in a set jointly across their
mirrored repetitions. This is a conditional signal test, not a universal 25% null.
"""
from __future__ import annotations

from collections import defaultdict
import math
import random


def validate_groups(labels, records):
    if len(labels) != len(records):
        raise ValueError("Labels and records differ in length")
    runs = defaultdict(list)
    for index, record in enumerate(records):
        label = labels[index]
        if label not in (0, 1, 2, 3) or record["class_id"] != label:
            raise ValueError("Invalid class mapping")
        runs[(str(record["subject_id"]), int(record["run_id"]))].append(index)
    groups = []
    for key in sorted(runs):
        indices = runs[key]
        if len(indices) != 8:
            raise ValueError("Expected eight selected events per run")
        by_set = defaultdict(list)
        by_label = defaultdict(list)
        times = []
        for index in indices:
            t = float(records[index]["event_start"])
            if not math.isfinite(t) or not t.is_integer() or t % 8 or not 0 < t < 224:
                raise ValueError("Expected original event onset in TR units")
            segment, slot = divmod(int(t), 56)
            if not 1 <= slot // 8 <= 6:
                raise ValueError("Selected event lies in a rest block")
            by_set[min(segment, 3 - segment)].append(index)
            by_label[int(labels[index])].append(t)
            times.append(t)
        if len(set(times)) != 8:
            raise ValueError("Duplicate event onsets")
        if set(by_label) != {0, 1, 2, 3} or any(
            len(ts) != 2 or sum(ts) != 224 for ts in by_label.values()
        ):
            raise ValueError("Labels do not follow mirrored repetitions")
        pairs = set()
        for segment in sorted(by_set):
            group = by_set[segment]
            pair = tuple(sorted({int(labels[i]) for i in group}))
            if len(group) != 4 or pair not in ((0, 2), (1, 3)):
                raise ValueError("Invalid condition set membership")
            pairs.add(pair)
            groups.append((group, pair))
        if pairs != {(0, 2), (1, 3)}:
            raise ValueError("Missing condition set")
    if not runs:
        raise ValueError("No runs")
    return groups


def permuted_labels(labels, records, permutations, seed):
    if not isinstance(permutations, int) or permutations < 1:
        raise ValueError("Expected a positive permutation count")
    groups = validate_groups(labels, records)
    rng = random.Random(seed)
    draws = [list(labels)]
    for _ in range(permutations):
        shuffled = list(labels)
        for indices, (first, second) in groups:
            if rng.getrandbits(1):
                for index in indices:
                    shuffled[index] = second if labels[index] == first else first
        draws.append(shuffled)
    return draws

"""Conditional design preserving null, amended 2026-09-25.

Preserves condition sets and mirrored repetitions. Observed fitting and
candidate selection are unchanged. This does not test the entire exploratory
research history or justify a nominal 25 percent null.
"""
from __future__ import annotations

import json
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.svm import SVC


protocol_paths = list(Path("/kaggle/input").rglob("protocol.py"))
if len(protocol_paths) != 1:
    raise RuntimeError(f"Expected one mounted protocol.py, found {protocol_paths}")
sys.path.insert(0, str(protocol_paths[0].parent))

from protocol import (  # noqa: E402
    balanced_accuracy,
    inner_splits,
    load_and_preprocess,
    outer_splits,
    run_keys,
    standardize,
)


PERMUTATIONS = 200
PERMUTATION_SEED = 20260824
C_VALUE = 1e-4

SOURCE_FAMILIES = [
    {
        "grid": 24,
        "entries": [
            (sigma, f"sigma{str(sigma).replace('.', 'p')}_offset_3_length_8_sequence")
            for sigma in [0.0, 0.7, 1.1, 1.4]
        ],
        "inputs": [f"/kaggle/input/thesis-nativesmooth-shard{s}" for s in range(3)],
        "path_filter": "nativesmooth",
    },
    {
        "grid": 32,
        "entries": [
            (sigma, f"sigma{str(sigma).replace('.', 'p')}_offset_3_length_8_sequence")
            for sigma in [0.0, 1.4, 1.8, 2.2]
        ],
        "inputs": [f"/kaggle/input/thesis-ns32-shard{s}" for s in range(3)],
        "path_filter": "ns32",
    },
    {
        "grid": 48,
        "entries": [(0.0, "grid48_offset_3_length_8_sequence")],
        "inputs": [f"/kaggle/input/thesis-grid48-shard{s}" for s in range(3)],
        "path_filter": "grid48",
    },
]


def candidate_name(grid: int, sigma: float) -> str:
    return f"grid{grid}_sigma{sigma}"


"""Conditional label randomization preserving the ds004044 acquisition design.

Condition on the selected event slots and condition set membership. Within each
subject and run, exchange the two selected labels in a set jointly across their
mirrored repetitions. This is a conditional signal test, not a universal 25% null.
"""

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




def standardized_kernels(
    block: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean, scale = standardize(block, train_idx)
    train = ((block[train_idx] - mean) / scale).astype(np.float64)
    evaluate = ((block[eval_idx] - mean) / scale).astype(np.float64)
    train_kernel = train @ train.T
    eval_kernel = evaluate @ train.T
    return train_kernel, eval_kernel


def predict(
    train_kernel: np.ndarray,
    eval_kernel: np.ndarray,
    train_labels: np.ndarray,
) -> np.ndarray:
    model = SVC(
        C=C_VALUE,
        kernel="precomputed",
        decision_function_shape="ovr",
        random_state=0,
        cache_size=6000,
    )
    model.fit(train_kernel, train_labels)
    scores = model.decision_function(eval_kernel)
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)
    return scores.argmax(axis=1).astype(np.int64)


blocks: dict[str, np.ndarray] = {}
candidates: list[str] = []
y = None
records = None

for family in SOURCE_FAMILIES:
    grid = family["grid"]
    for sigma, key in family["entries"]:
        name = candidate_name(grid, sigma)
        block, labels, loaded_records = load_and_preprocess(
            family["inputs"],
            key,
            expect_features=grid ** 3,
            path_filter=family["path_filter"],
        )
        if y is None:
            y = labels
            records = loaded_records
        else:
            if not np.array_equal(labels, y) or loaded_records != records:
                raise RuntimeError(f"{name}: labels or records differ")
        blocks[name] = block
        candidates.append(name)
        print(f"{name}: {block.shape}", flush=True)

assert y is not None and records is not None
class_count = int(y.max()) + 1
expected_record_hash = 'dcd2b3e38162626aff399cda855b409ed9acb5d1bc052744501e7a94afca9289'
canonical_records = sorted(records, key=lambda r: (r['subject_id'], r['run_id'], r['event_start']))
record_hash = hashlib.sha256(json.dumps(canonical_records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
if record_hash != expected_record_hash:
    raise RuntimeError('Mounted records do not match the 372 verified public run schedules')
label_draws = [np.asarray(row, dtype=np.int64) for row in
               permuted_labels(y.tolist(), records, PERMUTATIONS, PERMUTATION_SEED)]
expected_observed_folds = [0.8693181818181819, 0.7992424242424243, 0.9, 0.90625, 0.8875, 0.8229166666666666]
expected_observed_candidates = ['grid24_sigma1.1', 'grid32_sigma1.4', 'grid32_sigma1.8', 'grid24_sigma1.4', 'grid32_sigma1.4', 'grid24_sigma1.1']

# A single prespecified six fold partition keeps the exact null computationally
# tractable. The main point estimate remains the separate 30 fold confirmation.
splits = outer_splits(records, seeds=(11,))
outer_scores = np.full((len(label_draws), len(splits)), np.nan, dtype=np.float64)
selections: list[list[str]] = [[""] * len(splits) for _ in label_draws]

started = time.time()
for fold_position, split in enumerate(splits):
    print(f"\n{split['split']}", flush=True)
    inner = inner_splits(records, split["train_idx"])
    inner_scores = np.zeros((len(label_draws), len(candidates)), dtype=np.float64)

    for candidate_position, name in enumerate(candidates):
        candidate_started = time.time()
        for inner_split in inner:
            train_kernel, eval_kernel = standardized_kernels(
                blocks[name], inner_split["train_idx"], inner_split["val_idx"]
            )
            for draw_position, draw_labels in enumerate(label_draws):
                prediction = predict(
                    train_kernel,
                    eval_kernel,
                    draw_labels[inner_split["train_idx"]],
                )
                inner_scores[draw_position, candidate_position] += balanced_accuracy(
                    draw_labels[inner_split["val_idx"]], prediction, class_count
                ) / len(inner)
            del train_kernel, eval_kernel
        print(
            f"  inner {name}: {time.time() - candidate_started:.1f}s",
            flush=True,
        )

    selected_positions = inner_scores.argmax(axis=1)
    for draw_position, candidate_position in enumerate(selected_positions):
        selections[draw_position][fold_position] = candidates[int(candidate_position)]

    for candidate_position, name in enumerate(candidates):
        draw_positions = np.flatnonzero(selected_positions == candidate_position)
        if not len(draw_positions):
            continue
        train_kernel, eval_kernel = standardized_kernels(
            blocks[name], split["train_idx"], split["val_idx"]
        )
        for draw_position in draw_positions:
            draw_labels = label_draws[int(draw_position)]
            prediction = predict(
                train_kernel,
                eval_kernel,
                draw_labels[split["train_idx"]],
            )
            outer_scores[draw_position, fold_position] = balanced_accuracy(
                draw_labels[split["val_idx"]], prediction, class_count
            )
        del train_kernel, eval_kernel

    if abs(float(outer_scores[0, fold_position]) - expected_observed_folds[fold_position]) > 1e-12:
        raise RuntimeError('Observed fold failed exact archived reconstruction')
    if selections[0][fold_position] != expected_observed_candidates[fold_position]:
        raise RuntimeError('Observed selected candidate changed')
    progress = {'status': 'partial', 'completed_folds': fold_position + 1,
                'permutations': PERMUTATIONS,
                'scores_by_draw_and_fold': outer_scores[:, :fold_position+1].tolist(),
                'selections': [row[:fold_position+1] for row in selections]}
    Path('/kaggle/working/design_null_progress.json').write_text(json.dumps(progress, indent=2))
    if not np.isfinite(outer_scores[:, fold_position]).all():
        raise RuntimeError(f"Missing outer scores in {split['split']}")
    print(
        f"  observed selected {selections[0][fold_position]} "
        f"score {outer_scores[0, fold_position]:.4f}",
        flush=True,
    )

observed = float(outer_scores[0].mean())
null_scores = outer_scores[1:].mean(axis=1)
p_value = float((1 + np.sum(null_scores >= observed)) / (PERMUTATIONS + 1))

payload = {
    "status": "smoke" if PERMUTATIONS < 200 else "complete",
    "protocol": {
        "permutations": PERMUTATIONS,
        "permutation_seed": PERMUTATION_SEED,
        "shuffle_unit": "within subject run condition set with linked mirrored repetitions",
        "null_hypothesis": "no within set label information conditional on selected slots and set membership",
        "nominal_chance_comparison_valid": False,
        "record_sha256": record_hash,
        "protocol_library_sha256": hashlib.sha256(protocol_paths[0].read_bytes()).hexdigest(),
        "outer_folds": len(splits),
        "outer_seed": 11,
        "inner_subject_folds": 4,
        "selection_metric": "inner independent balanced accuracy",
        "candidates": candidates,
        "classifier": "linear SVC with precomputed exact linear kernel",
        "c_value": C_VALUE,
    },
    "observed": {
        "balanced_accuracy": observed,
        "fold_scores": outer_scores[0].tolist(),
        "selected_candidates": selections[0],
        "selected_counts": dict(Counter(selections[0])),
    },
    "null": {
        "scores": null_scores.tolist(),
        "mean": float(null_scores.mean()),
        "standard_deviation": float(null_scores.std()),
        "maximum": float(null_scores.max()),
        "p_value": p_value,
        "selected_candidates_by_draw": selections[1:],
    },
    "runtime_seconds": float(time.time() - started),
    "observed_reconstruction_passed": True,
    "null_fold_scores": outer_scores[1:].tolist(),
}

output_path = Path("/kaggle/working/design_aware_pipeline_null.json")
output_path.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2), flush=True)

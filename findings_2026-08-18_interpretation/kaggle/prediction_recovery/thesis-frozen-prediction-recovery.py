# --- frozen protocol, inlined for Kaggle -------------------------------------------
# Kaggle kernels cannot import from this repository, so the pieces of the frozen
# protocol that every analysis depends on are reproduced here verbatim in behaviour:
# checkpoint ordering, subject-wise fold construction, subject-run centering, per-lag
# detrending, train-only standardization, and the design-constrained assignment rule.
#
# Ordering matters. load_checkpoints sorts by filename, and the fold assignment is a
# seeded shuffle of the sorted subject list, so any change in ordering silently changes
# every fold. With sharded extraction the subjects arrive split across several mounted
# directories, so they are gathered and re-sorted by subject id rather than by path.
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # noqa: BLE001
    linear_sum_assignment = None


def load_sharded(input_dirs, keys):
    """Load subject checkpoints spread across mounted kernel outputs."""
    paths = _gather(input_dirs)
    features = {k: [] for k in keys}
    labels, records = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            for k in keys:
                features[k].append(data[k].astype(np.float32))
            labels.append(data["labels"].astype(np.int64))
            records.extend(json.loads(str(data["records_json"])))
    print(f"loaded {len(paths)} subjects", flush=True)
    return ({k: np.concatenate(v, axis=0) for k, v in features.items()},
            np.concatenate(labels, axis=0), records)


def _gather(input_dirs, path_filter=None):
    """Find subject checkpoints under mounted kernel outputs.

    Kaggle does not necessarily mount a chained kernel's output at
    /kaggle/input/<slug>/, so rather than assume a layout this searches the given
    directories and then falls back to scanning /kaggle/input entirely. On failure it
    prints what is actually mounted, because a wrong path assumption is otherwise
    indistinguishable from an empty upstream.
    """
    paths = []
    for directory in input_dirs:
        if Path(directory).exists():
            paths.extend(Path(directory).rglob("sub-*.npz"))
    if not paths:
        root = Path("/kaggle/input")
        if root.exists():
            paths = list(root.rglob("sub-*.npz"))
    if path_filter is not None:
        # Several extractions can be mounted at once, and each holds the same subject
        # ids under different keys. Without a filter a subject would be loaded twice and
        # the record list would no longer line up with the feature rows.
        paths = [p for p in paths if path_filter in str(p)]
    if not paths:
        root = Path("/kaggle/input")
        listing = sorted(str(p) for p in root.rglob("*"))[:40] if root.exists() else []
        raise ValueError(
            f"No sub-*.npz found. Tried {input_dirs} (filter={path_filter}) then a full "
            f"scan of /kaggle/input. Mounted contents (first 40): {listing}")
    return sorted(paths, key=lambda p: p.name)


def load_and_preprocess(input_dirs, key, expect_features=None, path_filter=None):
    """Load, preprocess and reduce to the lag-mean block one subject at a time.

    Both preprocessing steps group by subject-run, so they are entirely within-subject
    and can be applied as each file is read. Only the lag-mean survives, which is what
    every decoder here consumes.

    That matters at large grids. Holding the full event x lag x feature array for a
    48^3 grid would need about 10 GB before any copy; reducing per subject holds one
    subject's lags at a time and the final block is a single lag-mean.
    """
    paths = _gather(input_dirs, path_filter)
    blocks, labels, records = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            sequence = data[key].astype(np.float32)
            subject_records = json.loads(str(data["records_json"]))
            labels.append(data["labels"].astype(np.int64))
        if expect_features is not None and sequence.shape[2] != expect_features:
            raise ValueError(
                f"{path.name}: expected {expect_features} features, "
                f"got {sequence.shape[2]}")
        blocks.append(
            preprocess_sequence(sequence, subject_records).mean(axis=1, dtype=np.float32))
        records.extend(subject_records)
        del sequence
    print(f"loaded and preprocessed {len(paths)} subjects", flush=True)
    return (np.concatenate(blocks, axis=0), np.concatenate(labels, axis=0), records)


def outer_splits(records, fold_count=6, seeds=(11, 23, 37, 51, 71)):
    all_idx = np.arange(len(records), dtype=np.int64)
    subjects = np.asarray([str(r["subject_id"]) for r in records])
    subject_list = np.asarray(sorted(set(subjects.tolist())))
    splits = []
    for seed in seeds:
        shuffled = subject_list.copy()
        np.random.default_rng(seed).shuffle(shuffled)
        for fold_idx in range(fold_count):
            held_out = shuffled[fold_idx::fold_count].tolist()
            val_mask = np.isin(subjects, held_out)
            splits.append({"split": f"subject_seed_{seed}_fold_{fold_idx}",
                           "train_idx": all_idx[~val_mask], "val_idx": all_idx[val_mask]})
    return splits


def inner_splits(records, train_idx, fold_count=4):
    subjects = np.asarray([str(records[int(i)]["subject_id"]) for i in train_idx])
    subject_list = np.asarray(sorted(set(subjects.tolist())))
    out = []
    for fold_idx in range(fold_count):
        held_out = subject_list[fold_idx::fold_count].tolist()
        mask = np.isin(subjects, held_out)
        out.append({"train_idx": train_idx[~mask], "val_idx": train_idx[mask]})
    return out


def run_keys(records):
    return np.asarray([f'{r["subject_id"]}|run-{int(r["run_id"])}' for r in records])


def center_by_subject_run(x, records):
    keys = run_keys(records)
    out = x.copy()
    for key in sorted(set(keys.tolist())):
        mask = keys == key
        out[mask] -= out[mask].mean(axis=0)
    return out


def temporal_detrend_by_subject_run(x_centered, records, degree=1):
    if degree < 1:
        return x_centered.copy()
    keys = run_keys(records)
    out = x_centered.astype(np.float64)
    for key in sorted(set(keys.tolist())):
        indices = np.flatnonzero(keys == key)
        times = np.asarray([float(records[i]["event_start"]) for i in indices],
                           dtype=np.float64)
        times -= times.mean()
        times /= max(float(np.std(times)), 1e-8)
        design = np.stack([times ** p for p in range(1, degree + 1)], axis=1)
        design -= design.mean(axis=0, keepdims=True)
        q, _ = np.linalg.qr(design)
        group_x = out[indices]
        out[indices] = group_x - q @ (q.T @ group_x)
    return out.astype(np.float32)


def preprocess_sequence(sequence, records):
    for lag in range(sequence.shape[1]):
        sequence[:, lag] = temporal_detrend_by_subject_run(
            center_by_subject_run(sequence[:, lag], records), records, 1)
    return sequence


def standardize(x, train_idx):
    mean = x[train_idx].mean(axis=0, dtype=np.float64)
    scale = x[train_idx].std(axis=0, dtype=np.float64)
    scale[scale < 1e-8] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def mean_smooth(x, shape, kernel_size, batch_size=256):
    if kernel_size <= 1:
        return x
    radius = kernel_size // 2
    result = np.empty_like(x, dtype=np.float32)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        volumes = x[start:stop].reshape((-1, *shape))
        padded = np.pad(volumes, ((0, 0), (radius, radius), (radius, radius),
                                  (radius, radius)), mode="reflect")
        smoothed = np.zeros_like(volumes, dtype=np.float32)
        for dx in range(kernel_size):
            for dy in range(kernel_size):
                for dz in range(kernel_size):
                    smoothed += padded[:, dx:dx + shape[0], dy:dy + shape[1],
                                       dz:dz + shape[2]]
        result[start:stop] = (smoothed / float(kernel_size ** 3)).reshape(stop - start, -1)
    return result


def balanced_assign_group(scores):
    group_size, class_count = scores.shape
    per_class = group_size // class_count
    if group_size % class_count != 0 or linear_sum_assignment is None:
        return scores.argmax(axis=1).astype(np.int64)
    expanded = np.repeat(scores, per_class, axis=1)
    row_idx, col_idx = linear_sum_assignment(-expanded)
    assignment = np.empty(group_size, dtype=np.int64)
    assignment[row_idx] = col_idx // per_class
    return assignment


def apply_balanced_assignment(scores, val_idx, records):
    pred = scores.argmax(axis=1).astype(np.int64)
    grouped = defaultdict(list)
    for local_pos, record_idx in enumerate(val_idx):
        r = records[int(record_idx)]
        grouped[f'{r["subject_id"]}|run-{int(r["run_id"])}'].append(local_pos)
    for positions in grouped.values():
        positions = sorted(positions,
                           key=lambda p: records[int(val_idx[p])]["event_start"])
        pred[positions] = balanced_assign_group(scores[positions])
    return pred


def balanced_accuracy(y_true, y_pred, class_count):
    recalls = []
    for c in range(class_count):
        mask = y_true == c
        if int(mask.sum()):
            recalls.append(float((y_pred[mask] == c).sum()) / int(mask.sum()))
    return float(np.mean(recalls)) if recalls else 0.0


def svm_scores(block, y, train_idx, eval_idx, c_value=1e-4):
    """Linear SVM via a precomputed kernel.

    For a linear SVM the precomputed kernel is exactly the inner-product matrix, so no
    dual basis or eigendecomposition is needed: kernel_train = X X^T directly.
    """
    from sklearn.svm import SVC
    mean, scale = standardize(block, train_idx)
    x_train = ((block[train_idx] - mean) / scale).astype(np.float64)
    x_eval = ((block[eval_idx] - mean) / scale).astype(np.float64)
    model = SVC(C=c_value, kernel="precomputed", decision_function_shape="ovr",
                random_state=0)
    model.fit(x_train @ x_train.T, y[train_idx])
    return model.decision_function(x_eval @ x_train.T).astype(np.float64)


def evaluate(block, y, records, splits, class_count, c_value=1e-4, label=""):
    out = {"independent": [], "balanced": []}
    for split in splits:
        scores = svm_scores(block, y, split["train_idx"], split["val_idx"], c_value)
        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)
        for rule, prediction in (
            ("independent", scores.argmax(axis=1).astype(np.int64)),
            ("balanced", apply_balanced_assignment(scores, split["val_idx"], records)),
        ):
            out[rule].append(balanced_accuracy(y[split["val_idx"]], prediction, class_count))
    if label:
        print(f"  {label}: indep {np.mean(out['independent']):.4f} "
              f"balanced {np.mean(out['balanced']):.4f}", flush=True)
    return out
# --- end protocol ------------------------------------------------------------------

# ====================================================================================
"""Jointly select spatial resolution and native smoothing inside subject folds.

Separate confirmatory runs established that native Gaussian smoothing survives nested
selection at 24 cubed and that the finest tested unsmoothed grid survives nested
selection across 16, 24, 32, and 48 cubed. This experiment closes the remaining
interaction by selecting from both native smoothing extractions in the same inner
subject folds. No held out subject contributes to the candidate choice.

The primary metric is independent balanced accuracy. Balanced assignment is retained
as a secondary complete run protocol. Per subject rows are saved for paired bootstrap
inference and for the final public benchmark.
"""
import json
import numpy as np
from collections import defaultdict

SOURCE_FAMILIES = [
    {
        "grid": 24,
        "entries": [
            (sigma, f"sigma{str(sigma).replace('.', 'p')}_offset_3_length_8_sequence")
            for sigma in [0.0, 0.7, 1.1, 1.4]
        ],
        "inputs": [f"/kaggle/input/thesis-nativesmooth-shard{s}" for s in range(3)],
        "path_filter": "nativesmooth",
        "expected_sigma0": 0.8098,
    },
    {
        "grid": 32,
        "entries": [
            (sigma, f"sigma{str(sigma).replace('.', 'p')}_offset_3_length_8_sequence")
            for sigma in [0.0, 1.4, 1.8, 2.2]
        ],
        "inputs": [f"/kaggle/input/thesis-ns32-shard{s}" for s in range(3)],
        "path_filter": "ns32",
        "expected_sigma0": 0.8233,
    },
    {
        "grid": 48,
        "entries": [(0.0, "grid48_offset_3_length_8_sequence")],
        "inputs": [f"/kaggle/input/thesis-grid48-shard{s}" for s in range(3)],
        "path_filter": "grid48",
        "expected_sigma0": 0.8447,
    },
]
TOLERANCE = 0.004


def candidate_name(grid, sigma):
    return f"grid{grid}_sigma{sigma}"


"""Guards and descriptive summaries for frozen prediction recovery, not model selection."""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_split(records, train_idx, val_idx):
    train, val = list(map(int, train_idx)), list(map(int, val_idx))
    require(len(set(train)) == len(train) and len(set(val)) == len(val), "Duplicate indices")
    require(train and val and not set(train) & set(val), "Empty or overlapping partitions")
    require(all(0 <= i < len(records) for i in train + val), "Invalid index")
    a = {str(records[i]['subject_id']) for i in train}
    b = {str(records[i]['subject_id']) for i in val}
    require(not a & b, "Subject leakage")


def record_digest(records):
    canonical = sorted(records, key=lambda r: (r['subject_id'], r['run_id'], r['event_start']))
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def metrics(y, prediction):
    cm = confusion_matrix(y, prediction, labels=[0, 1, 2, 3])
    return {
        'balanced_accuracy': float(balanced_accuracy_score(y, prediction)),
        'macro_f1': float(f1_score(y, prediction, labels=[0, 1, 2, 3], average='macro', zero_division=0)),
        'mcc': float(matthews_corrcoef(y, prediction)),
        'confusion_matrix': cm.tolist(),
        'class_recall': (np.diag(cm) / cm.sum(axis=1)).tolist(),
        'observations': len(y),
    }


def audit_predictions(payload, expected, expected_record_hash):
    records, folds = payload['records'], payload['folds']
    require(payload['status'] == 'complete', 'Incomplete reproduction')
    require(record_digest(records) == expected_record_hash, 'Record digest changed')
    require(len(records) == 2976 and len(folds) == 30, 'Incomplete cohort or folds')
    subjects = {str(r['subject_id']) for r in records}
    runs = {(str(r['subject_id']), int(r['run_id'])) for r in records}
    require(len(subjects) == 62 and len(runs) == 372, 'Cohort counts changed')
    y = np.asarray([r['class_id'] for r in records])
    require(set(y.tolist()) == {0, 1, 2, 3}, 'Class mapping changed')
    selections, coverage = Counter(), defaultdict(list)
    grouped = {rule: defaultdict(lambda: [[], []]) for rule in ('independent', 'balanced')}
    fold_metrics = {rule: [] for rule in grouped}
    seen = set()
    for number, fold in enumerate(folds):
        check_split(records, fold['train_idx'], fold['val_idx'])
        require(set(fold['train_idx']) | set(fold['val_idx']) == set(range(len(records))), 'Missing partition rows')
        seed = (11, 23, 37, 51, 71)[number // 6]
        name = f'subject_seed_{seed}_fold_{number % 6}'
        require(fold['split'] == name and name not in seen, 'Changed fold ordering')
        seen.add(name)
        # Reconstruct the actual frozen split, not only its subject disjointness.
        ordered = np.asarray(sorted(subjects))
        np.random.default_rng(seed).shuffle(ordered)
        held = set(ordered[number % 6::6].tolist())
        idx = [i for i, r in enumerate(records) if str(r['subject_id']) in held]
        require(fold['val_idx'] == idx, 'Frozen subject split changed')
        coverage[seed].extend(idx)
        candidates = expected['protocol']['candidates']
        means = fold['inner_candidate_means']
        require(set(means) == set(candidates) and all(np.isfinite(list(means.values()))), 'Invalid inner scores')
        best = max(candidates, key=lambda c: means[c])
        require(fold['selected_candidate'] == best, 'Selection does not follow inner scores')
        selections[best] += 1
        scores = np.asarray(fold['decision_scores'])
        require(scores.shape == (len(idx), 4) and np.isfinite(scores).all(), 'Invalid decision scores')
        require(fold['independent'] == scores.argmax(axis=1).tolist(), 'Independent prediction changed')
        for rule in grouped:
            pred = np.asarray(fold[rule])
            require(pred.shape == (len(idx),) and set(pred.tolist()) <= {0, 1, 2, 3}, 'Invalid predictions')
            if rule == 'balanced':
                from scipy.optimize import linear_sum_assignment
                positions = defaultdict(list)
                for pos, i in enumerate(idx):
                    positions[(records[i]['subject_id'], records[i]['run_id'])].append(pos)
                for pos in positions.values():
                    pos.sort(key=lambda p: records[idx[p]]['event_start'])
                    require(len(pos) == 8, 'Incomplete assignment run')
                    row, col = linear_sum_assignment(-np.repeat(scores[pos], 2, axis=1))
                    assignment = np.empty(8, dtype=int)
                    assignment[row] = col // 2
                    require(np.array_equal(pred[pos], assignment), 'Balanced assignment changed')
            measured = metrics(y[idx], pred)
            require(abs(measured['balanced_accuracy'] - expected['nested_folds'][rule][number]) <= 1e-12,
                    'Archived fold score failed reconstruction')
            fold_metrics[rule].append({'split': name, **measured})
            for pos, i in enumerate(idx):
                r = records[i]
                for key in ('all', f'seed:{seed}', f'subject:{r["subject_id"]}',
                            f'run:{r["subject_id"]}:{r["run_id"]}'):
                    grouped[rule][key][0].append(int(y[i]))
                    grouped[rule][key][1].append(int(pred[pos]))
    require(dict(selections) == {k: v for k, v in expected['selected_counts'].items() if v},
            'Archived candidate counts changed')
    for idx in coverage.values():
        require(sorted(idx) == list(range(len(records))), 'Seed has missing or duplicated predictions')
    result = {'status': 'prediction_reconstruction_passed', 'subjects': 62, 'runs': 372,
              'events': 2976, 'outer_folds': 30, 'predictions_per_rule': 14880,
              'interpretation': 'Descriptive repeated predictions, not 14880 independent observations.',
              'rules': {}}
    for rule, groups in grouped.items():
        summaries = {k: metrics(*v) for k, v in groups.items()}
        for subject, target in expected['per_subject_means'][rule].items():
            require(abs(summaries[f'subject:{subject}']['balanced_accuracy'] - target) <= 1e-12,
                    'Archived subject mean changed')
        result['rules'][rule] = {'folds': fold_metrics[rule], 'groups': summaries}
    return result

EXPECTED = json.loads('{"protocol": {"outer_folds": 30, "inner_subject_folds": 4, "selection_metric": "inner independent balanced accuracy", "candidates": ["grid24_sigma0.0", "grid24_sigma0.7", "grid24_sigma1.1", "grid24_sigma1.4", "grid32_sigma0.0", "grid32_sigma1.4", "grid32_sigma1.8", "grid32_sigma2.2", "grid48_sigma0.0"], "validation_anchors": {"grid24_sigma0.0": 0.8098, "grid32_sigma0.0": 0.8233, "grid48_sigma0.0": 0.8447}}, "summary": {"grid24_sigma0.0": {"independent": 0.8097601010101009, "balanced": 0.8486174242424241}, "grid24_sigma0.7": {"independent": 0.8544570707070708, "balanced": 0.8864962121212122}, "grid24_sigma1.1": {"independent": 0.8638068181818181, "balanced": 0.8943371212121214}, "grid24_sigma1.4": {"independent": 0.8647790404040404, "balanced": 0.8969065656565657}, "grid32_sigma0.0": {"independent": 0.8232828282828285, "balanced": 0.8684343434343434}, "grid32_sigma1.4": {"independent": 0.862020202020202, "balanced": 0.8921527777777778}, "grid32_sigma1.8": {"independent": 0.8613888888888888, "balanced": 0.8914078282828284}, "grid32_sigma2.2": {"independent": 0.8579987373737373, "balanced": 0.8890467171717173}, "grid48_sigma0.0": {"independent": 0.8446590909090907, "balanced": 0.8855681818181819}, "nested": {"independent": 0.8627083333333334, "balanced": 0.8929482323232324}}, "selected_counts": {"grid24_sigma0.0": 0, "grid24_sigma0.7": 0, "grid24_sigma1.1": 6, "grid24_sigma1.4": 11, "grid32_sigma0.0": 0, "grid32_sigma1.4": 11, "grid32_sigma1.8": 2, "grid32_sigma2.2": 0, "grid48_sigma0.0": 0}, "nested_folds": {"independent": [0.8693181818181819, 0.7992424242424243, 0.9, 0.90625, 0.8875, 0.8229166666666666, 0.8939393939393938, 0.8617424242424242, 0.8916666666666666, 0.9020833333333333, 0.8354166666666667, 0.825, 0.8958333333333334, 0.8768939393939393, 0.8520833333333333, 0.8708333333333333, 0.8395833333333333, 0.7979166666666666, 0.884469696969697, 0.8939393939393939, 0.7458333333333333, 0.8958333333333334, 0.8479166666666667, 0.8937499999999999, 0.8920454545454546, 0.8825757575757577, 0.9083333333333334, 0.7999999999999999, 0.925, 0.7833333333333333], "balanced": [0.9242424242424242, 0.8106060606060606, 0.9375, 0.9354166666666668, 0.9125, 0.8520833333333333, 0.9318181818181818, 0.9015151515151516, 0.8958333333333334, 0.9312499999999999, 0.86875, 0.8562500000000001, 0.9261363636363636, 0.9090909090909091, 0.8875000000000001, 0.9, 0.875, 0.8583333333333334, 0.8901515151515152, 0.9166666666666667, 0.7833333333333333, 0.9333333333333332, 0.8729166666666667, 0.9166666666666666, 0.9090909090909091, 0.9128787878787878, 0.9416666666666667, 0.8270833333333332, 0.9375, 0.8333333333333334]}, "per_subject_means": {"independent": {"sub-02": 0.6958333333333334, "sub-13": 0.9333333333333333, "sub-14": 0.8208333333333332, "sub-18": 0.9791666666666666, "sub-21": 0.9333333333333333, "sub-39": 0.8, "sub-43": 0.9416666666666667, "sub-44": 0.7874999999999999, "sub-53": 0.9583333333333334, "sub-56": 0.7958333333333334, "sub-65": 0.8875, "sub-03": 0.8958333333333334, "sub-09": 0.9708333333333334, "sub-16": 0.8958333333333334, "sub-17": 0.6, "sub-24": 0.8416666666666668, "sub-29": 0.9541666666666666, "sub-36": 0.7791666666666666, "sub-42": 0.3208333333333333, "sub-48": 0.8166666666666667, "sub-54": 0.7541666666666667, "sub-60": 0.875, "sub-10": 0.9083333333333334, "sub-12": 0.8583333333333334, "sub-20": 0.9375, "sub-22": 0.8666666666666666, "sub-30": 0.9583333333333333, "sub-31": 0.9083333333333332, "sub-47": 0.9, "sub-58": 0.9083333333333332, "sub-59": 0.7958333333333333, "sub-61": 0.9333333333333332, "sub-01": 0.975, "sub-25": 0.9708333333333334, "sub-26": 0.9416666666666667, "sub-27": 0.8916666666666666, "sub-34": 0.75, "sub-37": 0.8916666666666666, "sub-49": 0.9083333333333334, "sub-62": 0.9833333333333332, "sub-66": 0.9208333333333332, "sub-68": 0.8958333333333333, "sub-04": 0.9791666666666666, "sub-06": 0.975, "sub-07": 0.8916666666666666, "sub-11": 0.9666666666666666, "sub-23": 0.8833333333333332, "sub-46": 0.9125, "sub-50": 0.8958333333333333, "sub-51": 0.8583333333333332, "sub-63": 0.7125, "sub-67": 0.8291666666666668, "sub-05": 0.8749999999999998, "sub-08": 0.9625, "sub-32": 0.9458333333333332, "sub-33": 0.9083333333333334, "sub-35": 0.9041666666666666, "sub-38": 0.8833333333333334, "sub-45": 0.875, "sub-52": 0.21666666666666665, "sub-55": 0.8416666666666666, "sub-57": 0.8541666666666667}, "balanced": {"sub-02": 0.8583333333333334, "sub-13": 0.9916666666666666, "sub-14": 0.8583333333333334, "sub-18": 0.9666666666666666, "sub-21": 0.95, "sub-39": 0.8333333333333334, "sub-43": 0.9833333333333332, "sub-44": 0.875, "sub-53": 0.9833333333333332, "sub-56": 0.825, "sub-65": 0.9083333333333334, "sub-03": 0.9, "sub-09": 1.0, "sub-16": 0.8333333333333333, "sub-17": 0.6083333333333334, "sub-24": 0.825, "sub-29": 0.9583333333333333, "sub-36": 0.825, "sub-42": 0.37083333333333335, "sub-48": 0.8333333333333334, "sub-54": 0.7625, "sub-60": 0.925, "sub-10": 0.9749999999999999, "sub-12": 0.9083333333333334, "sub-20": 0.9166666666666667, "sub-22": 0.9, "sub-30": 0.9916666666666666, "sub-31": 0.9416666666666667, "sub-47": 0.925, "sub-58": 0.9583333333333333, "sub-59": 0.9333333333333332, "sub-61": 0.9833333333333332, "sub-01": 0.975, "sub-25": 1.0, "sub-26": 0.9625, "sub-27": 0.9083333333333334, "sub-34": 0.8333333333333334, "sub-37": 0.9166666666666667, "sub-49": 0.9583333333333334, "sub-62": 0.9916666666666666, "sub-66": 0.9333333333333333, "sub-68": 0.9, "sub-04": 1.0, "sub-06": 0.9583333333333333, "sub-07": 0.9, "sub-11": 1.0, "sub-23": 0.9166666666666667, "sub-46": 0.9250000000000002, "sub-50": 0.9666666666666666, "sub-51": 0.9, "sub-63": 0.7166666666666666, "sub-67": 0.8916666666666668, "sub-05": 0.8666666666666666, "sub-08": 1.0, "sub-32": 0.9666666666666666, "sub-33": 0.9083333333333334, "sub-35": 0.9916666666666666, "sub-38": 0.9083333333333334, "sub-45": 0.9166666666666667, "sub-52": 0.2416666666666667, "sub-55": 0.8541666666666666, "sub-57": 0.8666666666666666}}}')
EXPECTED_RECORD_HASH = 'dcd2b3e38162626aff399cda855b409ed9acb5d1bc052744501e7a94afca9289'
import platform, scipy, sklearn
recovery = {'status': 'partial', 'records': [], 'folds': [], 'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}
recovery['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

blocks, candidates, anchors = {}, [], {}
y, records = None, None
for family in SOURCE_FAMILIES:
    grid = family["grid"]
    anchors[candidate_name(grid, 0.0)] = family["expected_sigma0"]
    for sigma, key in family["entries"]:
        name = candidate_name(grid, sigma)
        block, labels, recs = load_and_preprocess(
            family["inputs"],
            key,
            expect_features=grid ** 3,
            path_filter=family["path_filter"],
        )
        if y is None:
            y, records = labels, recs
        else:
            assert np.array_equal(labels, y), f"{name}: labels differ"
            assert recs == records, f"{name}: records differ"
        blocks[name] = block
        candidates.append(name)
        print(f"{name}: {block.shape}", flush=True)

require(record_digest(records) == EXPECTED_RECORD_HASH, 'Public record digest changed')
require(len(records) == 2976 and np.array_equal(y, [r['class_id'] for r in records]), 'Invalid labels')
require(all(np.isfinite(b).all() for b in blocks.values()), 'Nonfinite features')
recovery['records'] = records
class_count = int(y.max()) + 1
splits = outer_splits(records)

fixed = {}
for name in candidates:
    fixed[name] = evaluate(blocks[name], y, records, splits, class_count, label=name)
for name, expected in anchors.items():
    observed = float(np.mean(fixed[name]["independent"]))
    if abs(observed - expected) > TOLERANCE:
        raise SystemExit(
            f"VALIDATION FAILED: {name} {observed:.4f} != {expected:.4f}"
        )
    print(f"VALIDATION PASSED: {name} {observed:.4f}", flush=True)

nested = {"independent": [], "balanced": []}
selected = []
per_subject = {"independent": defaultdict(list), "balanced": defaultdict(list)}

for split in splits:
    check_split(records, split['train_idx'], split['val_idx'])
    inner = inner_splits(records, split["train_idx"])
    means = {}
    for name in candidates:
        vals = []
        for isp in inner:
            check_split(records, isp['train_idx'], isp['val_idx'])
            require(set(isp['train_idx']) | set(isp['val_idx']) == set(split['train_idx']), 'Inner split escaped training set')
            s = svm_scores(blocks[name], y, isp["train_idx"], isp["val_idx"])
            vals.append(balanced_accuracy(y[isp["val_idx"]],
                                          s.argmax(axis=1).astype(np.int64), class_count))
        means[name] = float(np.mean(vals))
    best = max(candidates, key=lambda candidate: means[candidate])
    selected.append(best)

    val_idx = split["val_idx"]
    s = svm_scores(blocks[best], y, split["train_idx"], val_idx)
    grouped = defaultdict(list)
    for local_pos, record_idx in enumerate(val_idx):
        grouped[str(records[int(record_idx)]["subject_id"])].append(local_pos)
    for rule, prediction in (
        ("independent", s.argmax(axis=1).astype(np.int64)),
        ("balanced", apply_balanced_assignment(s, val_idx, records)),
    ):
        nested[rule].append(balanced_accuracy(y[val_idx], prediction, class_count))
        for subject, positions in grouped.items():
            per_subject[rule][subject].append(balanced_accuracy(
                y[val_idx][positions], prediction[positions], class_count))
    recovered_fold = {
        'split': split['split'], 'train_idx': split['train_idx'].tolist(),
        'val_idx': val_idx.tolist(), 'inner_candidate_means': means,
        'selected_candidate': best, 'decision_scores': s.tolist(),
        'independent': s.argmax(axis=1).astype(np.int64).tolist(),
        'balanced': apply_balanced_assignment(s, val_idx, records).tolist(),
    }
    position = len(recovery['folds'])
    for rule in ('independent', 'balanced'):
        require(abs(nested[rule][-1] - EXPECTED['nested_folds'][rule][position]) <= 1e-12,
                'Archived outer score failed reconstruction')
    recovery['folds'].append(recovered_fold)
    Path('/kaggle/working/prediction_recovery.progress.json').write_text(json.dumps(recovery))
    print(f"{split['split']} selected {best} -> "
          f"{nested['independent'][-1]:.4f}", flush=True)

summary = {
    name: {rule: float(np.mean(values)) for rule, values in fixed[name].items()}
    for name in candidates
}
summary["nested"] = {r: float(np.mean(v)) for r, v in nested.items()}
counts = {name: selected.count(name) for name in candidates}
json.dump({
    "protocol": {
        "outer_folds": 30,
        "inner_subject_folds": 4,
        "selection_metric": "inner independent balanced accuracy",
        "candidates": candidates,
        "validation_anchors": anchors,
    },
    "summary": summary,
    "selected_counts": counts,
    "nested_folds": nested,
    "per_subject_means": {r: {s: float(np.mean(v)) for s, v in d.items()}
                          for r, d in per_subject.items()},
}, open("/kaggle/working/joint_preprocessing_nested.json", "w"), indent=2)

print("\n  candidate             independent   balanced")
for name in candidates:
    print(f"  {name:<21} {summary[name]['independent']:.4f}        "
          f"{summary[name]['balanced']:.4f}")
print(f"  nested    {summary['nested']['independent']:.4f}        "
      f"{summary['nested']['balanced']:.4f}")
print(f"selected: {counts}")
best_fixed = max(candidates, key=lambda name: summary[name]["independent"])
print(f"\noracle candidate {best_fixed}: {summary[best_fixed]['independent']:.4f}")
print(f"nested:            {summary['nested']['independent']:.4f}")
print(f"nesting cost:      "
      f"{summary[best_fixed]['independent'] - summary['nested']['independent']:+.4f}")

recovery['status'] = 'complete'
audit = audit_predictions(recovery, EXPECTED, EXPECTED_RECORD_HASH)
Path('/kaggle/working/prediction_recovery.json').write_text(json.dumps(recovery))
Path('/kaggle/working/prediction_recovery.audit.json').write_text(json.dumps(audit, indent=2))
print('PREDICTION RECOVERY PASSED: 30 folds, 62 subjects, 2976 events', flush=True)

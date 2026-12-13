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


"""Kaggle only. Frozen arm gate, paired contrast and shared response ablation."""
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

work = Path('/kaggle/working')
require(work.is_dir() and Path('/kaggle/input').is_dir(), 'Requires Kaggle')
source = list(Path('/kaggle/input').rglob('prediction_recovery.json'))
require(len(source)==1,'Missing archive')
archive = json.loads(source[0].read_text())
records = archive['records']
require(record_digest(records)=='dcd2b3e38162626aff399cda855b409ed9acb5d1bc052744501e7a94afca9289'
        and len(archive['folds'])==30,'Unexpected archive')
splits = outer_splits(records)
y = np.array([r['class_id'] for r in records])
people = np.array([r['subject_id'] for r in records])
runs = np.array([r['run_id'] for r in records])

def save(stage):
    report['stage'] = stage
    tmp = work/'timing.tmp'
    tmp.write_text(json.dumps(report,allow_nan=False))
    tmp.replace(work/'timing.json')
    print(stage,flush=True)


"""Inserted by build_functional_alignment.py. All numeric work runs on Kaggle."""

"""Kaggle only. Average discrete outcomes, never ensemble across label sets."""
from itertools import combinations
paths = list(Path('/kaggle/input').rglob('alignment.json'))
require(len(paths)==1,'Missing five run archive')
prior = json.loads(paths[0].read_text())
require(prior['stage']=='complete','Incomplete reference')
budgets = {1:5,2:10,5:1}

"""Fixed correction rules for all budgets. Positive margin means forearm."""

"""Time weighting of the frozen personalized arm decision. Kaggle only."""
report = dict(primary='personal2 vs D2 arm accuracy',folds=[],budgets=budgets)
methods = ['D','personal','shared']
shape = (5,len(y))
hits = {m+str(k):np.zeros(shape,int) for k in budgets for m in methods}
prefix = {name:np.full(shape,-1) for name in hits}
seen = {k:np.zeros(shape,int) for k in budgets}
frozen = np.full(shape,-1)
vote = frozen.copy()
lag_scores = np.full((*shape,8),np.nan)

def sequences(inputs,key,grid_size,path_filter):
    data = np.empty((len(y),8,grid_size),np.float32)
    labs,rows = [],[]
    for p in _gather(inputs,path_filter):
        with np.load(p,allow_pickle=False) as f:
            r = json.loads(str(f['records_json']))
            a = preprocess_sequence(f[key].astype(np.float32),r)
            require(a.shape==(48,8,grid_size),'Invalid time axis')
            data[len(rows):len(rows)+len(r)] = a
            rows.extend(r)
            labs.extend(f['labels'])
    return data,np.array(labs),rows

def weights(profile,k):
    # Nonnegative evidence shrunk toward the original uniform rule.
    a = np.maximum(profile,0.)
    if a.sum()<1e-10:
        return np.full(8,1/8)
    return (k*a/a.sum()+np.full(8,2/8))/(k+2)

def unpatch(w):
    g = round(w.size**(1/3))//4
    return w.reshape(g,g,g,4,4,4).transpose(0,3,1,4,2,5).reshape(-1)


def corrected(z,t,vcal):
    # Fit a ridge update to signed margin residuals centered within calibration arms.
    # Calibration rows only determine the scale, coefficients and threshold.
    center = z.mean(0)
    z = z-center
    gram = z@z.T
    penalty = np.trace(gram)/len(z)
    require(penalty>0,'Degenerate arm calibration')
    residual = t-vcal
    residual -= residual.mean()
    alpha = np.linalg.solve(gram+penalty*np.eye(len(z)),residual)
    return z.T@alpha


def patches(x):
    g = round(x.shape[1]**(1/3))
    n = g//4
    return x.reshape(len(x),n,4,n,4,n,4).transpose(1,3,5,0,2,4,6).reshape(n**3,len(x),64)

def rotate(person,reference,weight):
    # Solve min ||A R - B||^2 + ||R - I||^2 with R orthogonal per patch.
    # Only the span of the eight local templates needs to rotate.
    def normalize(z):
        a = patches(z-z.mean(0))
        return a/np.maximum(np.linalg.norm(a,axis=(1,2),keepdims=True),1e-10)
    a,b = normalize(person),normalize(reference)
    q,_ = np.linalg.qr(np.concatenate([a,b],axis=1).transpose(0,2,1))
    aq,bq = a@q,b@q
    u,_,vt = np.linalg.svd(aq.transpose(0,2,1)@bq+np.eye(8))
    r = u@vt
    change = q@((r-np.eye(8))@(q.transpose(0,2,1)@weight))
    aligned = weight+change
    np.testing.assert_allclose(np.linalg.norm(aligned),np.linalg.norm(weight),rtol=1e-7)
    require(np.linalg.norm(aq@r-bq)<=np.linalg.norm(aq-bq)+1e-7,'Alignment objective failed')
    return aligned

def evaluate(i,block):
    fold = archive['folds'][i]
    sp = splits[i]
    tr,va = sp['train_idx'],sp['val_idx']
    check_split(records,tr,va)
    require(sp['split']==fold['split'] and tr.tolist()==fold['train_idx'] and
            va.tolist()==fold['val_idx'],'Split changed')
    mu,sd = standardize(block,tr)
    x = ((block[tr]-mu)/sd).astype(float)
    v = ((block[va]-mu)/sd).astype(float)
    model = SVC(C=1e-4,kernel='precomputed',decision_function_shape='ovr',random_state=0)
    model.fit(x@x.T,y[tr])
    kernel = v@x.T
    scores = model.decision_function(kernel)
    base = scores.argmax(1)
    require(base.tolist()==fold['independent'] and
            np.allclose(scores,fold['decision_scores'],rtol=0,atol=1e-5),'Replay failed')
    # Recover the frozen forearm vs upper arm hyperplane, checked against sklearn.
    model.decision_function_shape='ovo'
    margin = model.decision_function(kernel)[:,-1]
    sv = model.support_
    first = int(model.n_support_[:2].sum())
    middle = first+model.n_support_[2]
    coef = np.r_[model.dual_coef_[2,first:middle],model.dual_coef_[2,middle:]]
    w = coef@x[sv[first:]]
    bias = model.intercept_[-1]
    np.testing.assert_allclose(v@w+bias,margin,atol=1e-6)
    require(np.array_equal(model.classes_,np.arange(4)),'Class order changed')
    ref = np.stack([x[y[tr]==c].mean(0) for c in range(4)])
    wp = patches(w[None,:]).transpose(0,2,1)
    if not report['folds']:
        np.testing.assert_allclose(rotate(ref,ref,wp),wp,atol=1e-7)
        np.testing.assert_allclose((patches(v[:8])@wp).sum(0).ravel()+bias,margin[:8],atol=1e-6)


    seed = i//6
    require((frozen[seed,va]==-1).all(),'Repeated fold')
    frozen[seed,va] = base
    for subject in np.unique(people[va]):
        local = np.flatnonzero(people[va]==subject)
        require(len(local)==48,'Incomplete subject')


        if subject==np.unique(people[va])[0]:
            # Estimate population timing on training participants only.
            summary_profile = np.zeros(8)
            train_arm = tr[y[tr]>=2]
            for rows in np.array_split(train_arm,24):
                contrast = np.where(y[rows]==2,1.,-1.)
                summary_profile += ((seq[rows]@(w/sd))*contrast[:,None]).sum(0)
            summary_profile /= len(train_arm)
        waves = ((seq[va[local]]-mu)/sd).astype(float)
        source = waves@w+bias
        lag_scores[seed,va[local]] = source
        np.testing.assert_allclose(source.mean(1),margin[local],atol=2e-4)

        for k,nchoices in budgets.items():
            for selected in combinations(range(1,7),k):
                mask = np.isin(runs[va[local]],selected)
                cal,test = local[mask],local[~mask]
                require(len(cal)==8*k and not np.intersect1d(runs[va[cal]],runs[va[test]]).size,
                        'Test run in calibration')
                labels = y[va[cal]]
                require(np.array_equal(np.bincount(labels),[2*k]*4),'Calibration labels')
                personal = np.stack([v[cal[labels==c]].mean(0) for c in range(4)])
                aligned = rotate(personal,ref,wp)


                vote[seed,va[test]] = np.where(base[test]>=2,np.where(margin[test]>=0,2,3),base[test])
                arms = cal[labels>=2]
                z = v[arms]
                t = np.where(y[va[arms]]==2,1.,-1.)
                assert len(arms)==4*k and abs(t.sum())==0
                # Use identical input rows and penalty with either initial weight.
                am = (patches(v[local])@aligned).sum(0).ravel()+bias
                ac = am[np.searchsorted(local,arms)]
                at = am[np.searchsorted(local,test)]
                delta = corrected(z,t,margin[arms])
                delta_aligned = corrected(z,t,ac)
                shrink = k/(k+1.)
                def recenter(cal_margin,test_margin):
                    return test_margin-shrink*cal_margin.mean()


                fixed = recenter(ac+z@delta_aligned,at+v[test]@delta_aligned)
                personal_profile = (source[np.searchsorted(local,arms)]*t[:,None]).mean(0)
                test_rows = np.searchsorted(local,test)
                vector = unpatch(aligned)+delta_aligned
                np.testing.assert_allclose(v[test]@vector+bias,at+v[test]@delta_aligned,atol=1e-6)
                # Preserve the original bias and calibration midpoint exactly.
                lagged = waves[test_rows]@vector
                lagged -= lagged.mean(1,keepdims=True)
                scores_by_method = dict(D=fixed,personal=fixed+lagged@weights(personal_profile,k),
                                        shared=fixed+lagged@weights(summary_profile,k))
                idx = va[test]
                seen[k][seed,idx] += 1
                for method,m in scores_by_method.items():
                    require(np.isfinite(m).all(),'Nonfinite timing')
                    name = method+str(k)
                    p = np.where(base[test]>=2,np.where(m>=0,2,3),base[test])
                    hits[name][seed,idx] += p==y[idx]
                    if selected==tuple(range(1,k+1)):
                        prefix[name][seed,idx] = p
            require((seen[k][seed,va[local]]==nchoices).all(),'Choice count mismatch')
    report['folds'].append(dict(split=sp['split'],candidate=fold['selected_candidate'],
                                source_profile=summary_profile.tolist()))
    save(f'Validated {len(report["folds"])}/30')

with threadpool_limits(limits=3):
    for family in SOURCE_FAMILIES[:2]:
        grid = family['grid']
        for sigma,key in family['entries']:
            name = candidate_name(grid,sigma)
            indices = [i for i,f in enumerate(archive['folds']) if f['selected_candidate']==name]
            if not indices:
                continue
            seq,labels,recs = sequences(family['inputs'],key,grid**3,family['path_filter'])
            require(recs==records and np.array_equal(labels,y),'Records changed')
            block = seq.mean(axis=1,dtype=np.float32)
            for i in indices:
                evaluate(i,block)
            del block,seq



require(np.array_equal(frozen,prior['predictions']['frozen']),'Frozen replay failed')
ids = np.unique(people)
require(len(ids)==62 and len(report['folds'])==30,'Incomplete evaluation')
draw = np.random.default_rng(20261212).integers(62,size=(20000,62))
def compare(a,b,mask):
    diff = a.astype(float)-b
    per = np.array([diff[:,mask&(people==s)].mean() for s in ids])
    return dict(delta=float(per.mean()),ci=np.quantile(per[draw].mean(1),[.025,.975]).tolist(),
                seeds=diff[:,mask].mean(1).tolist(), better=int((per>1e-9).sum()),
                worse=int((per< -1e-9).sum()))


require(np.array_equal(vote,prior['predictions']['arm_vote']),'Arm vote mismatch')


paths = list(Path('/kaggle/input').rglob('boundary.json'))
require(len(paths)==1,'Missing boundary reference')
reference = json.loads(paths[0].read_text())
require(reference['stage']=='complete','Incomplete comparator')
data,chron = {},{}
for name,h in hits.items():
    k = int(name[-1])
    require(np.array_equal(prefix[name]>=0,np.broadcast_to(runs>k,shape)),'Invalid prefix')
    if name.startswith('D'):
        require(np.array_equal(h,reference['correct_counts'][name]) and
                np.array_equal(prefix[name],reference['prefix_predictions'][name]),'Replay failed '+name)
    data[name] = h/budgets[k]
    chron[name] = prefix[name]==y

def summarize(values,mask):
    out = {}
    for name,a in values.items():
        rec = dict(upper=float(a[:,mask&(y==3)].mean()),forearm=float(a[:,mask&(y==2)].mean()),
                   arms=float(a[:,mask&(y>=2)].mean()),overall=float(a[:,mask].mean()))
        if name.startswith('personal'):
            for control in ['D'+name[-1],'shared'+name[-1]]:
                rec['vs_'+control] = {label:compare(a,values[control],mask&sel)
                    for label,sel in [('upper',y==3),('forearm',y==2),('arms',y>=2)]}
        out[name]=rec
    return out
report['summary'] = summarize(data,runs>=1)
report['test_run6'] = summarize(chron,runs==6)
for k in (1,2):
    report[f'test_after_{k}'] = summarize({n:v for n,v in chron.items() if n.endswith(str(k))},runs>k)
require(np.isfinite(lag_scores).all(),'Missing source scores')
signed = lag_scores.mean(0)*np.where(y==2,1.,-1.)[:,None]
profiles = np.array([[signed[(people==s)&(runs%2==parity)&(y>=2)].mean(0)
                      for s in ids] for parity in [1,0]])
def similarity(x):
    x = x-x.mean(-1,keepdims=True)
    return np.sum(np.prod(x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12),axis=0),axis=-1)
residual = similarity(profiles-profiles.mean(1,keepdims=True))
stable = (frozen==(y^1)).all(0)&(y>=2)
require(stable.sum()==139,'Persistent subset changed')
lookup = {(r['subject_id'],r['run_id'],r['event_start']):j for j,r in enumerate(records)}
previous = np.array([lookup.get((s,r,t-8),-1) for s,r,t in lookup])
report['timing'] = dict(seconds=list(range(6,21,2)),mean=profiles.mean((0,1)).tolist(),
    first=signed[(runs==1)&(y>=2)].mean(0).tolist(),later=signed[(runs>1)&(y>=2)].mean(0).tolist(),
    odd_even=float(similarity(profiles).mean()),residual=float(residual.mean()),
    residual_ci=np.quantile(residual[draw].mean(1),[.025,.975]).tolist(),
    peak_agreement=float((profiles[0].argmax(1)==profiles[1].argmax(1)).mean()),
    persistent=signed[stable].mean(0).tolist())
report['context'] = {}
for label,cond in [('leg',(previous>=0)&(y[previous]<2)),('arm',(previous>=0)&(y[previous]>=2)),
                   ('untracked',previous<0)]:
    mask = cond&(y>=2)
    report['context'][label]=dict(n=int(mask.sum()),persistent=int(stable[mask].sum()),
                                swap_rate=float((frozen[:,mask]==(y[mask]^1)).mean()) if mask.any() else None)
report['correct_counts'] = {k:v.tolist() for k,v in hits.items()}
report['prefix_predictions'] = {k:v.tolist() for k,v in prefix.items()}
print({m:s['arms'] for m,s in report['summary'].items()},flush=True)
save('complete')

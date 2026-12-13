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


"""Kaggle only. The builder prepends the frozen protocol and registration function."""
import subprocess
import sys
import io
import gzip
import requests
from sklearn.svm import SVC
from scipy.ndimage import map_coordinates, gaussian_filter
from threadpoolctl import threadpool_limits

work = Path('/kaggle/working')
require(work.is_dir() and Path('/kaggle/input').is_dir(), 'Requires Kaggle')
try:
    import SimpleITK as sitk
    import nibabel as nib
except ImportError:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','SimpleITK==2.5.3','nibabel'])
    import SimpleITK as sitk
    import nibabel as nib
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
session = requests.Session()
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
session.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=[429,500,502,503,504])))

def reference(name,digest):
    path = Path('/tmp')/name
    url = 'https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_'+name
    r = session.get(url,timeout=90)
    r.raise_for_status()
    require(hashlib.sha256(r.content).hexdigest()==digest,'Template changed')
    path.write_bytes(r.content)
    return sitk.ReadImage(str(path),sitk.sitkFloat32)

def volume(subject,denoised):
    stem = f'{subject}_ses-1_task-motor_run-1_space-T1w_desc-preproc_bold'
    url = f'https://s3.amazonaws.com/openneuro.org/ds004044/derivatives/fmriprep/{subject}/'+stem
    url += '_denoised.nii.gz' if denoised else '.nii.gz'
    end = 65535 if denoised else 8388607
    with session.get(url,headers={'Range':f'bytes=0-{end}'},stream=True,timeout=120) as r:
        r.raise_for_status()
        with gzip.GzipFile(fileobj=r.raw) as f:
            h = nib.Nifti1Header.from_fileobj(f)
            if denoised:
                return h
            f.seek(int(h['vox_offset']))
            shape = h.get_data_shape()[:3]
            dtype = h.get_data_dtype()
            raw = np.frombuffer(f.read(int(np.prod(shape))*dtype.itemsize),dtype=dtype).reshape(shape,order='F')
            slope,offset = h.get_slope_inter()
            x = raw.astype(float) if slope is None else raw.astype(float)*slope+offset
            print(subject, 'NIfTI scaling',slope,offset,'intensity',np.percentile(x,[1,50,99]),flush=True)
            return h,x.astype('f')


"""Kaggle only. Exploratory spatial correspondence, no classifier fitting."""
from scipy.stats import rankdata
from itertools import combinations

def archived(name):
    paths = list(Path('/kaggle/input').rglob(name))
    require(len(paths)==1,name)
    d = json.loads(paths[0].read_text())
    require(d['stage']=='complete',name)
    return d

reg = archived('regional.json')['registration']
align = archived('alignment.json')['predictions']
ids = np.unique(people)
require(len(ids)==62 and set(ids)==set(reg),'Subjects')
pred = np.full((5,len(y)),-1)
for j,f in enumerate(archive['folds']):
    sp = splits[j]
    check_split(records,sp['train_idx'],sp['val_idx'])
    require(f['val_idx']==sp['val_idx'].tolist(),'Fold mismatch')
    pred[j//6,f['val_idx']] = f['independent']
require(np.array_equal(pred,align['frozen']) and (pred>=0).all(),'Frozen replay')
ix = np.array([[[np.flatnonzero((people==s)&(runs==r)&(y==c)) for c in range(4)]
                for r in range(1,7)] for s in ids])
require(ix.shape==(62,6,4,2),'Design')
stable = (pred==(y^1)).all(0)
errors = stable[ix[:,:,2:]].sum((2,3))
require(errors.sum()==139 and (errors.sum(1)>0).sum()==47,'Persistent errors')
gain = ((np.asarray(align['aligned'])==y).astype(float)-(pred==y)).mean(0)[ix[:,:,2:]].mean((2,3))
dice = np.array([reg[s]['dice'] for s in ids])
atlas = reference('res-02_atlas-HOCPA_desc-th25_dseg.nii.gz','b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41')
labels = sitk.GetArrayFromImage(atlas).T
region = np.isin(labels,[7,17,26,22,23,24,32,36,47,48])
coords = np.argwhere(region)[::2]
sensor = np.isin(labels[tuple(coords.T)],[7,17,26])
physical = (np.array(atlas.GetDirection()).reshape(3,3)@(coords*atlas.GetSpacing()).T).T+atlas.GetOrigin()
# Reference physical coordinates are LPS, as are the archived fixed to moving transforms.
def grid(s):
    h = volume(s,True)
    affine = np.diag([-1.,-1.,1.,1.])@h.get_best_affine()
    t = reg[s]
    a = np.asarray(t['transform'][:9]).reshape(3,3)
    b = np.asarray(t['transform'][9:])
    c = np.asarray(t['center'])
    world = (physical-c)@a.T+c+b
    native = (world-affine[:3,3])@np.linalg.inv(affine[:3,:3]).T
    return (native*31/(np.array(h.get_data_shape()[:3])-1)).T
grids = []
for s in ids:
    grids.append(grid(s))
    print('Geometry',s,flush=True)
valid = np.all((np.array(grids)>=0)&(np.array(grids)<=31),axis=(0,1))
require(valid[sensor].mean()>.9 and valid[~sensor].mean()>.9,'Field of view')
block,targets,recs = load_and_preprocess([], 'sigma1p4_offset_3_length_8_sequence',32**3,'ns32')
require(records==recs and np.array_equal(y,targets),'Input mismatch')
# Average only within run and class. Contrast before interpolation.
maps = []
for j,g in enumerate(grids):
    m = block[ix[j]].mean(2)
    contrasts = np.stack([m[:,2]-m[:,3],m[:,0]-m[:,1]])
    maps.append([[map_coordinates(v.reshape(32,32,32),g,order=1) for v in pair] for pair in contrasts])
maps = np.asarray(maps,dtype=float)
require(np.isfinite(maps).all(),'Missing voxels')
draws = np.random.default_rng(20261213).integers(62,size=(10000,62))
def unit(z):
    z = z-z.mean(-1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-10)
def corr(x,y):
    return (unit(x)*unit(y)).sum(-1)
def association(x,y):
    # Two split correlations averaged, resampling participants jointly across splits.
    def rho(a,b):
        return corr(rankdata(a,axis=-1),rankdata(b,axis=-1))
    both = rho(x,y)
    bs = np.mean([rho(a[draws],b[draws]) for a,b in zip(x,y)],axis=0)
    return dict(rho=float(both.mean()),splits=both.tolist(),ci=np.quantile(bs,[.025,.975]).tolist())
def adjusted(x,y,reliability,strength):
    def fit(idx):
        z = np.stack([x[:,idx],reliability[:,idx],strength[:,idx],
                      np.broadcast_to(dice[idx],x[:,idx].shape)],axis=-1)
        z = (z-z.mean(-2,keepdims=True))/np.maximum(z.std(-2,keepdims=True),1e-10)
        return (np.linalg.pinv(z)@y[:,idx,...][...,None])[...,0,0].mean(0)
    return dict(errors_per_sd=float(fit(np.arange(62))),ci=np.quantile(fit(draws),[.025,.975]).tolist())
def location(avg,group,xyz):
    distances = []
    for side in [-1,1]:
        mask = xyz[:,0]*side>0
        for sign in [-1,1]:
            def peak(x):
                a = sign*x[:,mask]
                n = max(1,a.shape[1]//10)
                return xyz[mask][np.argpartition(a,-n,axis=1)[:,-n:]].mean(1)
            distances.append(np.linalg.norm(peak(avg)-peak(group),axis=1))
    return np.mean(distances,axis=0)

def analyze(z,xyz):
    results = defaultdict(list)
    for split in [0,1]:
        src = np.arange(6)%2==split
        train = z[:,src]
        avg = train.mean(1)
        group = (avg.sum(0)-avg)/61
        results['mismatch'].append(1-corr(avg,group))
        results['distance'].append(location(avg,group,xyz))
        results['repeat'].append(np.mean([corr(train[:,i],train[:,j]) for i,j in combinations(range(3),2)],0))
        results['strength'].append(avg.std(1))
        results['errors'].append(errors[:,~src].sum(1))
        results['upper'].append(stable[ix[:,~src,3]].sum((1,2)))
        results['forearm'].append(stable[ix[:,~src,2]].sum((1,2)))
        results['gain'].append(gain[:,~src].mean(1))
    d = {k:np.stack(v) for k,v in results.items()}
    out = {k:association(d['mismatch'],d[k]) for k in ['errors','upper','forearm','gain']}
    out['adjusted'] = adjusted(d['mismatch'],d['errors'],d['repeat'],d['strength'])
    out['distance_errors'] = association(d['distance'],d['errors'])
    out['median_distance_mm'] = float(np.median(d['distance']))
    out['reliability_errors'] = association(d['repeat'],d['errors'])
    out['median_repeat'] = float(np.median(d['repeat']))
    out['median_group_similarity'] = float(1-np.median(d['mismatch']))
    out['mismatch_consistency'] = float(corr(*rankdata(d['mismatch'],axis=1)))
    return out,d
report = dict(participants=62,errors=int(errors.sum()),sensor_voxels=int((sensor&valid).sum()),
              visual_voxels=int((~sensor&valid).sum()),stage='complete')
for name,z in [('sensor_arm',maps[:,0][:,:,sensor&valid]),('visual_arm',maps[:,0][:,:,~sensor&valid]),
               ('sensor_leg',maps[:,1][:,:,sensor&valid])]:
    require(z.shape[:2]==(62,6),'Map order')
    report[name],d = analyze(z,physical[valid & (~sensor if name=='visual_arm' else sensor)])
    np.savez_compressed(work/(name+'.npz'),subjects=ids,dice=dice,**d)
    print(name,report[name],flush=True)
(work/'correspondence.json').write_text(json.dumps(report,indent=2,allow_nan=False))

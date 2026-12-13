"""Exploratory error analysis of the frozen joint SVM. No model fitting."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from prediction_recovery_checks import audit_predictions, require

BASE = Path(__file__).resolve().parents[1] / "findings_2026-08-18_interpretation"
EXP = BASE / "experiments"
NAMES = ["Left leg", "Right leg", "Forearm", "Upper arm"]


def read(path):
    return json.loads(path.read_text())


def verified_events(predictions, schedules):
    data = read(predictions)
    prov = read(BASE / "kaggle/prediction_recovery/build_provenance.json")
    require(data["code_sha256"] == prov["code_sha256"], "Code changed")
    audit_predictions(data, read(EXP / "joint_preprocessing_nested.raw.json"),
                      prov["expected_record_sha256"])
    lookup = {}
    schedules_by_run = {}
    for source in read(EXP / "motor_schedule_audit.raw.json")["sources"]:
        path = schedules / source["filename"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"], "Schedule changed")
        with path.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        subject = path.name.split("_")[0]
        run = int(path.name.split("_run-")[1].split("_")[0])
        schedules_by_run[subject, run] = tuple(row["trial_type"] for row in rows)
        for i, row in enumerate(rows):
            name = row["trial_type"].removesuffix(" movements")
            if name in NAMES:
                key = (subject, run, int(float(row["onset"]) / 2))
                lookup[key] = (NAMES.index(name), rows[i-1]["trial_type"], rows[i+1]["trial_type"])
    require(len(lookup) == 2976, "Missing events")
    keys = sorted(lookup)
    ix = {k: i for i, k in enumerate(keys)}
    order = []
    for r in data["records"]:
        key = (r["subject_id"], r["run_id"], r["event_start"])
        require(lookup[key][0] == r["class_id"], "Event mismatch")
        order.append(ix[key])
    require(sorted(order) == list(range(2976)), "Duplicate events")
    ids = sorted({k[0] for k in keys})
    groups = [(s, r) for s in ids for r in range(1, 7)]
    # Index axes are participant, run, class, mirrored occurrence.
    pairs = {}
    for i, k in enumerate(keys):
        pairs.setdefault((*k[:2], lookup[k][0]), []).append(i)
    grid = np.array([[pairs[s, r, c] for c in range(4)] for s, r in groups]).reshape(62, 6, 4, 2)
    times = np.array([k[2] for k in keys])[grid]
    require(np.all(times.sum(axis=3) == 224), "Mirror mismatch")
    return data, lookup, schedules_by_run, keys, order, ids, groups, grid


def analyze(predictions, schedules):
    data, lookup, schedules_by_run, keys, order, ids, groups, grid = verified_events(predictions, schedules)
    boot = np.random.default_rng(20261212).integers(62, size=(20000, 62))

    def adjusted(values):
        # Remove participant and exact task order effects before comparing runs.
        orders = [schedules_by_run[g] for g in groups]
        design = np.column_stack([np.repeat(np.eye(62), 6, axis=0),
                                  np.array([[o == t for t in sorted(set(orders))] for o in orders])])
        first = np.tile([1., 0, 0, 0, 0, 0], 62)
        residual = first - design @ np.linalg.lstsq(design, first, rcond=None)[0]
        require(residual @ residual > 1e-6, "Run and order are confounded")
        return float(residual @ values.ravel() / (residual @ residual))

    def estimate(x):
        x = np.asarray(x).reshape(62, -1)
        sums, counts = np.nansum(x, axis=1), np.isfinite(x).sum(axis=1)
        draws = sums[boot].sum(axis=1) / counts[boot].sum(axis=1)
        return [round(float(v), 5) for v in (sums.sum()/counts.sum(), *np.quantile(draws, [.025, .975]))]

    out = {"prediction_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
           "scope": "Exploratory. Estimates with participant percentile intervals conditional on saved fits.",
           "classes": NAMES}
    scores = np.full((5, 2976, 4), np.nan)
    for n, fold in enumerate(data["folds"]):
        scores[n//6, np.array(order)[fold["val_idx"]]] = fold["decision_scores"]
    require(np.isfinite(scores).all(), "Missing decisions")
    for c in (0, 2):
        margin = (scores[..., c] - scores[..., c+1])[:, grid[:,:,c:c+2]]
        diff = margin[:,:,:,0,:,None] - margin[:,:,:,1,None,:]
        auc = ((diff > 0) + 0.5*(diff == 0)).mean(axis=(0,3,4))
        out[NAMES[c]+" pair ranking"] = {
            "within_run_auc": estimate(auc),
            "adjusted_first_run_auc_difference": adjusted(auc),
            "run1_minus_later_auc": estimate(auc[:,0]-auc[:,1:].mean(1)),
            "by_run": auc.mean(0).tolist(),
        }
    for rule in ("independent", "balanced"):
        predictions_by_seed = np.full((5, 2976), -1, dtype=int)
        for n, fold in enumerate(data["folds"]):
            predictions_by_seed[n//6, np.array(order)[fold["val_idx"]]] = fold[rule]
        require((predictions_by_seed >= 0).all(), "Seed coverage")
        p = predictions_by_seed[:, grid]
        truth = np.arange(4)[None, None, :, None]
        wrong = (p != truth).mean(axis=0)
        swaps = (p == (truth ^ 1)).mean(axis=0)
        arm = swaps[:, :, 2:]
        leg = swaps[:, :, :2]
        # Across independent sets of runs, is the direction of confusion stable?
        bias = arm[:, :, 1].mean(-1) - arm[:, :, 0].mean(-1)
        odd, even = bias[:, ::2].mean(1), bias[:, 1::2].mean(1)
        result = {
            "class_recall": [estimate(1-wrong[:, :, c]) for c in range(4)],
            "arm_swap": estimate(arm), "leg_swap": estimate(leg),
            "arm_minus_leg_swap": estimate(arm-leg),
            "arm_swap_fraction_of_errors": float(arm.sum()/wrong.sum()),
            "upper_to_forearm_minus_reverse": estimate(bias),
            "direction_odd_even_r": float(np.corrcoef(odd, even)[0, 1]),
            "arm_swap_seed_counts_0_to_5": np.bincount(np.rint(arm.ravel()*5).astype(int), minlength=6).tolist(),
            "arm_swap_second_minus_first": estimate(arm[..., 1]-arm[..., 0]),
            "by_run": arm.mean(axis=(0, 2, 3)).tolist(),
            "subjects_arm_worse_than_leg": int((arm.sum((1,2,3)) > leg.sum((1,2,3)) + 1e-8).sum()),
            "arm_swap_rate_excluding_two_prior_qc_flags": float(arm[[s not in ("sub-42","sub-52") for s in ids]].mean()),
            "arm_swap_by_class": [estimate(arm[:,:,i]) for i in range(2)],
            "context": {}
        }
        result["arm_first_minus_later"] = estimate(arm[:,0]-arm[:,1:].mean(1))
        result["adjusted_first_run_arm_swap_difference"] = adjusted(arm.mean((2,3)))
        result["leg_first_minus_later"] = estimate(leg[:,0]-leg[:,1:].mean(1))
        result["arm_first_minus_later_by_class"] = [estimate(arm[:,0,i]-arm[:,1:,i].mean(1)) for i in range(2)]
        if rule == "independent":
            result["arm_direction_repeatability_ci"] = np.quantile(
                [np.corrcoef(odd[b], even[b])[0,1] for b in boot], [.025,.975]).tolist()
        for c in (2, 3):
            contexts = {}
            for side, label in [(1, "before"), (2, "after")]:
                neighbor = np.array([lookup[k][side] for k in keys])[grid[:, :, c]]
                for name in sorted(set(neighbor.ravel())):
                    mask = neighbor == name
                    eligible = mask.sum(axis=-1) == 1
                    if not eligible.any():
                        continue
                    delta = (swaps[:,:,c] * np.where(mask, 1, -1)).sum(axis=-1)
                    contexts[label+"_"+name] = [int(eligible.sum()), estimate(np.where(eligible, delta, np.nan))]
            result["context"][NAMES[c]] = contexts
        out[rule] = result
    return out


if __name__ == "__main__":
    report = analyze(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(report, indent=2, allow_nan=False))

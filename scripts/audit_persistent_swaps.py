"""Run chronology and descriptive audit of repeated errors in frozen predictions."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from audit_arm_errors import NAMES, read, require, verified_events


def seconds(value):
    h, m, s = value.split("T")[-1].split(":")
    return 3600 * int(h) + 60 * int(m) + float(s)


def timing(root, subject):
    path = root / (subject + ".tsv")
    if path.exists():
        with path.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        matches = [(re.search(r"task-motor_run-(\d+)_bold", row["filename"]), row)
                   for row in rows]
        times = {int(m[1]): seconds(row["acq_time"]) for m, row in matches if m}
        require(set(times) == set(range(1, 7)), "Missing scan")
        return [times[i] for i in range(1, 7)]
    return [seconds(read(root / f"{subject}_run-{r:02d}.json")["AcquisitionTime"])
            for r in range(1, 7)]


def analyze(folder, schedules):
    data, _, _, keys, order, ids, _, grid = verified_events(folder / "prediction_recovery.json", schedules)
    root = folder / "scans"
    starts = np.array([timing(root, s) for s in ids])
    gaps = np.diff(starts, axis=1)
    require(np.all(gaps > 0), "Check acquisition order")
    y = np.arange(4)[None,None,None,:,None]
    preds = {}
    for rule in ("independent", "balanced"):
        p = np.full((5, len(keys)), -1)
        for n, fold in enumerate(data["folds"]):
            p[n//6, np.array(order)[fold["val_idx"]]] = fold[rule]
        require((p >= 0).all(), "Missing predictions")
        preds[rule] = p[:,grid]
    swaps = preds["independent"] == (y ^ 1)
    arms = swaps[:,:,:,2:]
    stable = arms.all(0)
    require(stable.sum() == 139, "Unexpected persistent swap count")
    failures = stable.sum((2,3))
    corrected = (preds["balanced"] == y)[:,:,:,2:][:,stable].sum(0)
    onset = np.array([k[2] for k in keys])[grid[:,:,2:]]
    draws = np.random.default_rng(20261212).integers(62, size=(20000,62))

    def contrast(values):
        values = values.reshape(62,6,-1).mean(2)
        d = values[:,0] - values[:,1:].mean(1)
        ci = np.quantile(d[draws].mean(1), [.025,.975])
        return [values[:,0].mean(), values[:,1:].mean(), d.mean(), *ci]

    arm = arms.mean(0)
    scores = np.full((5, len(keys), 4), np.nan)
    for n, fold in enumerate(data["folds"]):
        scores[n//6, np.array(order)[fold["val_idx"]]] = fold["decision_scores"]
    margin = (scores[...,2]-scores[...,3])[:,grid[:,:,2:]]
    signed = margin * np.array([1,-1])[None,None,None,:,None]
    require(np.isfinite(signed).all() and not np.any(signed[...,None] == -signed[:,:,:,::-1,None,:]),
            "Nonfinite or tied arm comparisons")
    # Compare the true class margin with both opposite class events in the same run.
    wins = (signed[...,None] > -signed[:,:,:,::-1,None,:]).sum(-1)
    mirror_correct = (preds["independent"][:,:,:,2:] == y[...,2:,:]).all(0)[...,::-1]
    stable_rank_losses = (wins == 0).all(0) & stable
    stable_rank_wins = (wins == 2).all(0) & stable
    leg = swaps[:,:,:,:2].mean(0)
    first_delta = arm[:,0].mean((1,2))-arm[:,1:].mean((1,2,3))
    later = arm[:,1:].mean((1,3))
    diff = later[:,1]-later[:,0]
    # Count first run swaps in the direction more common in the other five runs.
    def alignment(mask):
        a = mask[:,0].sum(2)
        return [int(a[diff < -1e-8,0].sum()+a[diff > 1e-8,1].sum()),
                int(a[diff > 1e-8,0].sum()+a[diff < -1e-8,1].sum()),
                int(a[abs(diff)<=1e-8].sum())]

    report = {
        "scans_verified_in_order": len(ids),
        "median_start_spacing_seconds": np.median(gaps,axis=0).tolist(),
        "first_later_difference_ci": {
            "persistent": contrast(stable), "all_swaps": contrast(arm),
            "arm_minus_leg": contrast(arm-leg),
            "first_occurrence": contrast(arm[...,0]),
            "occurrence_interaction": contrast(arm[...,0]-arm[...,1]),
            "second_occurrence": contrast(arm[...,1]),
            "forearm": contrast(arm[:,:,0]), "upper_arm": contrast(arm[:,:,1]),
            "arm_predicted_leg": contrast((preds["independent"][:,:,:,2:]<2).mean(0)),
            "other_swaps": contrast(arm-stable),
        },
        "first_run_worse_tie_better": [int((first_delta>1e-8).sum()),int((abs(first_delta)<=1e-8).sum()),int((first_delta< -1e-8).sum())],
        "first_run_difference_leave_one_person_out_range": [float(f((first_delta.sum()-first_delta)/61)) for f in (min,max)],
        "persistent_by_run_class": stable.sum((0,3)).tolist(),
        "runs_by_persistent_count": np.bincount(failures.ravel(),minlength=5).tolist(),
        "people_by_persistent_count": np.bincount(failures.sum(1)).tolist(),
        "both_mirrors_persistent_pairs": int(stable.all(-1).sum()),
        "mirror_correct_every_seed": int((stable & mirror_correct).sum()),
        "balanced_correct_seeds_by_ordering": {
            name: np.bincount(corrected[mask[stable]], minlength=6).tolist()
            for name, mask in (("all", stable_rank_wins), ("none", stable_rank_losses),
                               ("mixed", stable & ~stable_rank_wins & ~stable_rank_losses))
        },
        "rank_losses_first_later": contrast(stable_rank_losses),
        "rank_wins_first_later": contrast(stable_rank_wins),
        "rank_wins_losses_mixed": [int(stable_rank_wins.sum()), int(stable_rank_losses.sum()),
                                   int((stable & ~stable_rank_losses & ~stable_rank_wins).sum())],
        "persistent_first_later_balanced_never_correct": contrast(stable & (preds["balanced"][:,:,:,2:] != y[...,2:,:]).all(0)),
        "first_run_both_mirrors_persistent_pairs": int(stable[:,0].all(-1).sum()),
        "first_run_agree_opposite_tie_later_bias": alignment(stable),
        "balanced_correct_seeds_histogram_among_139": np.bincount(corrected,minlength=6).tolist(),
        "persistent_in_prior_qc_flags": int(stable[[s in ("sub-42","sub-52") for s in ids]].sum()),
        "scan_hashes": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir()) if p.suffix in (".json",".tsv")}
    }
    events = []
    for i,r,c,t in np.argwhere(stable):
        events.append(dict(subject=ids[i], run=int(r+1), movement=NAMES[c+2],
                           onset_tr=int(onset[i,r,c,t]), mirror_swap_seeds=int(arms[:,i,r,c,1-t].sum()),
                           correct_pair_orderings_of_ten=int(wins[:,i,r,c,t].sum()),
                           balanced_correct_seeds=int((preds["balanced"][:,i,r,c+2,t]==c+2).sum())))
    (folder / "persistent_events.json").write_text(json.dumps(events,indent=2)+"\n")
    return report


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))

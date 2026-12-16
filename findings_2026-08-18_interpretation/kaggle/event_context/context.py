"""Matched information budgets on archived ds004044 event maps."""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "3"

import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.svm import SVC

seeds = [11, 23, 37, 51, 71]


def prefix(x):
    # For the first completed event no reference exists.
    out = x.copy()
    for j in range(1, x.shape[1]):
        out[:, j] -= x[:, :j+1].mean(1)
    return out


def load():
    blocks, labels, times, subjects = [], [], [], []
    for path in sorted(Path("/kaggle/input").rglob("sub-*.npz"), key=lambda p: p.name):
        with np.load(path, allow_pickle=False) as f:
            rows = json.loads(str(f["records_json"]))
            y = f["labels"].astype(int)
            seq = f["sigma0p0_offset_3_length_8_sequence"]
            assert seq.shape == (48, 8, 13824) and np.isfinite(seq).all()
            assert len(rows) == 48 and all(r["subject_id"] == path.stem for r in rows)
            assert np.array_equal(y, [r["class_id"] for r in rows])
            assert np.array_equal([int(r["run_id"]) for r in rows], np.repeat(np.arange(1,7),8))
            blocks.append(seq.mean(1, dtype=np.float64))
            labels.append(y)
            times.extend(r["event_start"] for r in rows)
            subjects.append(path.stem)
    assert len(subjects) == len(set(subjects)) == 62
    t = np.array(times, float).reshape(372,8)
    y = np.stack(labels).reshape(372,8)
    assert (np.diff(t, axis=1)>0).all()
    assert (np.sort(y, axis=1) == np.repeat(np.arange(4),2)).all()
    return np.stack(blocks).reshape(372,8,-1), y.ravel(), t


def evaluate(x, y):
    x = x.reshape(len(y), -1).astype(np.float32)
    scores = np.full((5,len(y),4), np.nan)
    fold_scores = []
    for i, seed in enumerate(seeds):
        people = np.random.default_rng(seed).permutation(62)
        for j in range(6):
            test = np.isin(np.arange(len(y))//48, people[j::6])
            assert np.isnan(scores[i,test]).all()
            train = x[~test]
            mu = train.mean(0, dtype=float).astype(np.float32)
            sd = train.std(0, dtype=float)
            sd[sd < 1e-8] = 1
            z = ((x-mu)/sd.astype(np.float32)).astype(float)
            a = z[~test]
            model = SVC(C=1e-4, kernel="precomputed", random_state=0)
            model.fit(a@a.T, y[~test])
            scores[i,test] = model.decision_function(z[test]@a.T)
            fold_scores.append(float((scores[i,test].argmax(1)==y[test]).mean()))
        print("finished", seed, flush=True)
    assert np.isfinite(scores).all()
    return scores, fold_scores


def main():
    x,y,t = load()
    for j in range(1,8):
        assert np.array_equal(prefix(x[:2,:j]), prefix(x[:2])[:,:j])
    centered = x-x.mean(1,keepdims=True)
    t -= t.mean(1, keepdims=True)
    q = t/np.linalg.norm(t,axis=1,keepdims=True)
    residual = centered-q[:,:,None]*np.einsum("ij,ijk->ik",q,centered)[:,None,:]
    answers, folds = {}, {}
    for name, data in [("detrend", residual), ("event", x), ("prefix", prefix(x)), ("full", centered)]:
        print(name, flush=True)
        s, folds[name] = evaluate(data,y)
        answers[name] = s.argmax(2)
        if name == "detrend":
            print("reconstruction", np.mean(folds[name]), flush=True)
            assert abs(np.mean(folds[name])-0.8098)<0.0002
            quota = np.repeat(np.arange(4),2)
            answers["counts"] = np.stack([
                quota[linear_sum_assignment(-row[:,quota])[1]]
                for row in s.reshape(-1,8,4)]).reshape(5,-1)
    weights = np.random.default_rng(20261216).multinomial(62, np.ones(62)/62, size=20000)/62
    def summary(a):
        participant = a.reshape(5,62,48).mean((0,2))
        return dict(mean=float(participant.mean()), ci=np.quantile(weights@participant,[.025,.975]).tolist(),
                    seed=a.mean(1).tolist(), position=a.reshape(-1,8).mean(0).tolist(),
                    arms=float(a[:,y>=2].mean()))
    acc = {k:(p==y).astype(int) for k,p in answers.items()}
    pairs = {}
    for b,a in zip(["event","prefix","full","detrend"],["prefix","full","detrend","counts"]):
        d = acc[a]-acc[b]
        pairs[a+"_minus_"+b] = dict(**summary(d), fixes=int((d>0).sum()), losses=int((d<0).sum()))
    result = dict(subjects=62, runs=372, events=len(y), seeds=seeds, folds=folds,
                  scores={k:summary(v) for k,v in acc.items()}, differences=pairs)
    Path("context.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

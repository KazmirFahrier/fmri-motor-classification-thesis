"""Kaggle only. Crossfit movement projections and a finite response model."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("/kaggle/input")
d = json.loads(next(root.rglob("prediction_recovery.json")).read_text())
records = d["records"]
assert len(records) == 2976 and len(d["folds"]) == 30
pred = np.full((5, len(records)), -1)
for i, f in enumerate(d["folds"]):
    idx = f["val_idx"]
    assert (pred[i//6, idx] == -1).all()
    assert not ({records[j]["subject_id"] for j in idx} &
                {records[j]["subject_id"] for j in f["train_idx"]})
    pred[i//6, idx] = f["independent"]
assert (pred >= 0).all()
lookup = {(e["subject_id"], e["run_id"], e["event_start"]): j for j,e in enumerate(records)}
subjects = sorted({k[0] for k in lookup})
assert len(subjects) == 62 and len(lookup) == 2976
rows = []
traces = []
for s in subjects:
    path, = root.rglob(s + ".npz")
    with np.load(path) as data:
        x = data["offset_0_length_16_sequence"]
        rec = json.loads(str(data["records_json"].item()))
        assert x.shape == (144,16,13824) and np.isfinite(x).all()
        assert np.array_equal(data["labels"], [e["class_id"] for e in rec])
    # The first rest block has no samples. All subsequent rest blocks
    # are captured by the preceding movement. No filling or averaging.
    bold = np.full((6,224,13824), np.nan, np.float32)
    schedule = np.full((6,29), 12)
    design = np.zeros((6,224,192))
    for e, block in zip(rec,x):
        r,t,c = e["run_id"]-1,e["event_start"],e["class_id"]
        assert e["subject_id"] == s and 8 <= t <= 216 and t%8 == 0
        assert schedule[r,t//8] == 12 and 0 <= c < 12
        schedule[r,t//8] = c
        dest = bold[r,t-8:t+8]
        known = np.isfinite(dest[:,0])
        assert np.array_equal(dest[known], block[known])
        dest[:] = block
        design[r,t-8:t+8,16*c:16*c+16] = np.eye(16)
        if c < 4:
            assert records[lookup[s,r+1,t]]["class_id"] == c
    assert np.isfinite(bold).all() and np.array_equal(schedule,schedule[:,::-1])
    assert all(list(np.bincount(a)) == [2]*12+[5] for a in schedule)
    bold -= bold.mean(axis=1,keepdims=True)
    centered = design - design.mean(axis=1,keepdims=True)
    contrasts = []
    for r,a in enumerate(schedule):
        contrasts.append(np.mean([bold[r,b*8-5:b*8].mean(0)*(5-2*a[b])
                                  for b in np.where(a<4)[0] if a[b]>=2],0))
    for r,a in enumerate(schedule):
        train = np.arange(6)!=r
        w = np.mean(np.array(contrasts)[train],0)
        w /= np.linalg.norm(w)
        scores = bold @ w
        scale = scores[train].std()
        assert scale > 0
        scores /= scale
        traces.append(scores[r])
        # Lag 0..15 for each movement, fixed ridge penalty, rest as reference.
        z = centered[train].reshape(-1,192)
        beta = np.linalg.solve(z.T@z + np.eye(192),z.T@scores[train].ravel()).reshape(12,16)
        beta = np.vstack([beta,np.zeros(16)])
        for b in np.flatnonzero((a==2)|(a==3)):
            t,c = 8*b,a[b]
            p = pred[:,lookup[s,r+1,t]]
            sign = 5-2*c
            measured = sign*scores[r,t-8:t+8]
            context = sign*np.r_[beta[a[b-1],8:],beta[a[b+1],:8]]
            row = dict(subject=s,run=r+1,start=t,arm=c,prev=a[b-1],following=a[b+1],
                       first=int(r==0),swap=np.mean(p==(c^1)),persistent=int(all(p==(c^1))),
                       correct=int(all(p==c)))
            for key,curve in (("observed",measured),("context",context),
                              ("residual",measured-context),("expected",sign*beta[c])):
                row.update({key+str(k):v for k,v in enumerate(curve)})
                for window,sl in dict(onset=slice(0,3),early=slice(3,6),late=slice(6,9),
                                      decoder=slice(3,11),tail=slice(11,16)).items():
                    row[key+"_"+window] = curve[sl].mean()
            rows.append(row)
    print(s,"verified",flush=True)

df = pd.DataFrame(rows)
assert len(df)==1488 and df.persistent.sum()==139 and (df["first"]*df.persistent).sum()==39
errors = df[df.persistent==1].copy()
errors["mirror"] = 224-errors.start
pairs = errors.merge(df[df.correct==1],left_on=["subject","run","arm","mirror"],
                     right_on=["subject","run","arm","start"],suffixes=("_err","_ok"),validate="1:1")
assert len(pairs)==67 and pairs.subject.nunique()==40
df.to_csv("responses.csv",index=False)
np.save("projections.npy",np.array(traces).reshape(62,6,224))
rng = np.random.default_rng(20261213)
cols = [k for k in df if k.startswith(("observed","context","residual","expected"))]
cols += ["swap","persistent"]
def compare(a,b):
    assert a.index.equals(b.index)
    diff = (a-b).to_numpy()
    weights = rng.multinomial(len(a),np.ones(len(a))/len(a),size=10000)/len(a)
    lo,hi = np.percentile(weights@diff,[2.5,97.5],axis=0)
    return {k:[float(v) for v in values] for k,values in zip(cols,zip(a.mean(),b.mean(),diff.mean(0),lo,hi))}
def side(tag):
    return pairs.rename(columns={k+tag:k for k in cols}).groupby("subject")[cols].mean()
def group(first):
    return df[df["first"]==first].groupby("subject")[cols].mean()
out = dict(subjects=subjects,run=compare(group(1),group(0)),paired=compare(side("_err"),side("_ok")),
           persistent_mean=errors[cols].mean().to_dict(),
           by_run=df.groupby("run")[cols].mean().to_dict(),
           context_counts={key:df.groupby(key).persistent.agg(["sum","size","mean"]).to_dict()
                           for key in ["prev","following"]})
# Adjust first run gap for schedule; descriptive, not causal.
controls = pd.get_dummies(df[["subject","arm","prev","following","start"]].astype(str),dtype=float)
v = df["first"].to_numpy()
u = v-controls.to_numpy()@np.linalg.lstsq(controls.to_numpy(),v,rcond=1e-9)[0]
assert u@u > 1
out["adjusted"] = {k:float(u@df[k]/(u@v)) for k in ("persistent","swap")}
Path("summary.json").write_text(json.dumps(out,allow_nan=False,indent=2))
print("complete",out["adjusted"])

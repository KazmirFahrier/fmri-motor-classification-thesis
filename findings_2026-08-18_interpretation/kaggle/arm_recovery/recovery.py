"""Offline subject contrast audit. No sign correction before prediction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path("/kaggle/input")
def source(name):
    file, = root.rglob(name)
    return file

d = json.loads(source("prediction_recovery.json").read_text())
subjects = json.loads(source("summary.json").read_text())["subjects"]
x = np.load(source("projections.npy"))
assert x.shape == (62,6,224) and np.isfinite(x).all()
events = pd.DataFrame(d["records"])
assert len(events)==2976 and len(d["folds"])==30
s = events.subject_id.map(subjects.index).to_numpy()
r = events.run_id.to_numpy()-1
t = events.event_start.to_numpy()-8
assert (t>=0).all() and (t<=208).all()
assert (np.bincount(6*s+r)==8).all()
pred = np.full((5,len(events)),-1)
margin = np.zeros_like(pred,dtype=float)
for i,f in enumerate(d["folds"]):
    j = f["val_idx"]
    assert not set(s[j]).intersection(s[f["train_idx"]])
    assert (pred[i//6,j]==-1).all()
    pred[i//6,j] = f["independent"]
    a = np.array(f["decision_scores"])
    margin[i//6,j] = a[:,2]-a[:,3]
assert np.isin(pred,[0,1,2,3]).all()
trace = x[s[:,None],r[:,None],t[:,None]+np.arange(16)]
score = trace[:,3:11].mean(1)
personal = np.where(score>0,2,3)
windows = np.array([trace[:,a:b].mean(1) for a,b in [(3,6),(6,9),(9,11)]])
agree = (windows*np.sign(score)>0).all(0)
methods = {"full":np.where((pred>=2)&(score!=0),personal,pred),
           "consistent":np.where((pred>=2)&agree,personal,pred)}

# Only now use outcomes, including a check against archived signed curves.
y = events.class_id.to_numpy()
arm = y>=2
persistent = arm & (pred==(y^1)).all(0)
assert persistent.sum()==139 and persistent[r==0].sum()==39
ref = pd.read_csv(source("responses.csv")).set_index(["subject","run","start"])
idx = list(zip(events.subject_id[arm],r[arm]+1,t[arm]+8))
assert len(ref)==1488 and ref.index.is_unique
signed = score*(5-2*y)
np.testing.assert_allclose(signed[arm],ref.loc[idx,"observed_decoder"],atol=1e-6)
assert np.array_equal(persistent[arm],ref.loc[idx,"persistent"])
events["personal_score"] = score
events["frozen_margin"] = margin.mean(0)
events["persistent"] = persistent
events["consistent"] = agree
events["personal_correct"] = personal==y
events.loc[arm].to_csv("audit.csv",index=False)
rng = np.random.default_rng(20261213)
weights = rng.multinomial(62,np.ones(62)/62,size=10000)/62
def ci(v):
    return [float(v.mean()),*np.percentile(weights@v,[2.5,97.5]).tolist()]
def by_subject(mask,a):
    return np.bincount(s[mask],weights=a[mask],minlength=62)/np.bincount(s[mask],minlength=62)
out = {}
for name,p in methods.items():
    assert (p[pred<2]==pred[pred<2]).all()
    fixed = (p==y).all(0)&persistent
    new = arm & (p==(y^1)).all(0)&~persistent
    helped = ((pred!=y)&(p==y)).mean(0)
    hurt = ((pred==y)&(p!=y)).mean(0)
    result = {}
    for key,mask in [("all",arm),("first",arm&(r==0)),("later",arm&(r>0)),
                     ("forearm",y==2),("upper",y==3)]:
        q = persistent&mask
        result[key] = dict(n=int(mask.sum()),persistent=int(q.sum()),fixed=int(fixed[mask].sum()),
            new_persistent=int(new[mask].sum()),stable_correct_lost=int(((pred==y).all(0)&new&mask).sum()),
            helped=float(helped[mask].sum()),hurt=float(hurt[mask].sum()),
            before=float((pred[:,mask]==y[mask]).mean()),after=float((p[:,mask]==y[mask]).mean()),
            gain=ci(by_subject(mask,helped-hurt)),
            frozen_signed=float((margin[:,q]*(5-2*y[q])).mean()),personal_signed=float(signed[q].mean()))
    def gap(a):
        return by_subject(arm&(r==0),a)-by_subject(arm&(r>0),a)
    swap = (p==(y^1)).mean(0)
    result["swap_gap"] = ci(gap(swap))
    result["gap_reduction"] = ci(gap((pred==(y^1)).mean(0)-swap))
    result["persistent_gap"] = ci(gap((p==(y^1)).all(0).astype(float)))
    result["four_class"] = [float((a==y).mean()) for a in (pred,p)]
    out[name] = result
Path("recovery.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print("Verified all 139 errors, 62 participants, 372 runs")

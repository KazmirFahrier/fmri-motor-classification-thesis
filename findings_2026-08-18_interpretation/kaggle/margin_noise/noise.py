"""Sensitivity analysis for a scalar measurement model, not a brain noise bound."""
import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr

data=json.loads(next(Path("/kaggle/input").rglob("prediction_recovery.json")).read_text())
records=data["records"]
subjects=sorted({e["subject_id"] for e in records})
m=np.full((5,62,6,2,2),np.nan)
for i,f in enumerate(data["folds"]):
    assert not ({records[j]["subject_id"] for j in f["train_idx"]}&
                {records[j]["subject_id"] for j in f["val_idx"]})
    for j,a in zip(f["val_idx"],f["decision_scores"]):
        e=records[j]
        if e["class_id"]<2:
            continue
        ix=i//6,subjects.index(e["subject_id"]),e["run_id"]-1,e["class_id"]-2,int(e["event_start"]>112)
        assert np.isnan(m[ix])
        m[ix]=a[2]-a[3]
assert np.isfinite(m).all()
rng=np.random.default_rng(20261213)
w=rng.multinomial(62,np.ones(62)/62,size=20000)/62
def ci(v):
    return [float(v.mean()),*np.quantile(w@v,[.025,.975]).tolist()]

# Class conditional normal scores with equal variances and equal priors.
# Estimate separate subject parameters without using test run scores.
out={}
for tag,h in [("all",m),("later",m[:,:,1:])]:
    results=[]
    for run in range(h.shape[2]):
        a=np.delete(h,run,axis=2)
        means=a.mean((2,4))
        offset=means.mean(-1)
        sep=means[:,:,0]-means[:,:,1]
        sd=a.transpose(0,1,3,2,4).reshape(5,62,2,-1).var(-1,ddof=1).mean(-1)**.5
        within=np.sqrt(np.mean((a[...,0]-a[...,1])**2,axis=(2,3))/2)
        # The model knows the orientation estimated from the other runs.
        def score(v):
            return (((v-offset[:,:,None,None])*np.sign(sep[:,:,None,None])*
                    np.array([1,-1])[None,None,:,None])>0).mean((2,3))
        test=h[:,:,run]
        observed=score(test)
        expected=ndtr(abs(sep)/(2*np.maximum(sd,1e-8)))
        expected_within=ndtr(abs(sep)/(2*np.maximum(within,1e-8)))
        results.append(np.stack([observed,expected,expected-observed,expected_within,
            expected_within-observed,within,sd,abs(sep)],axis=-1))
    z=np.stack(results).mean((0,1))
    out[tag]=dict(zip(["observed","normal","bias","repeat_only","repeat_bias",
        "repeat_sd","pooled_sd","separation"],map(ci,z.T)))
Path("noise.json").write_text(json.dumps(out,indent=2,allow_nan=False))

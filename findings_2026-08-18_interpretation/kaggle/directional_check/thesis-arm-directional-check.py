"""Post hoc score checks on disjoint runs."""
import numpy as np
from pathlib import Path
import json
from scipy.stats import rankdata

root=Path('/kaggle/input')
d=json.loads(next(root.rglob('prediction_recovery.json')).read_text())
maps=np.load(next(root.rglob('sensor_arm.npz')),allow_pickle=False)
r=d['records']
people=np.array([a['subject_id'] for a in r])
runs=np.array([a['run_id'] for a in r])
y=np.array([a['class_id'] for a in r])
ids=np.unique(people)
assert np.array_equal(ids,maps['subjects'])
scores=np.full((5,len(y)),np.nan)
pred=np.full((5,len(y)),-1)
for j,f in enumerate(d['folds']):
    x=np.array(f['decision_scores'])
    scores[j//6,f['val_idx']]=x[:,2]-x[:,3]
    pred[j//6,f['val_idx']]=x.argmax(1)
assert np.isfinite(scores).all()
stable=(pred==(y^1)).all(0)
ix=np.array([[[np.flatnonzero((people==s)&(runs%2==parity)&(y==c)) for c in [2,3]]
                for s in ids] for parity in [1,0]])
assert ix.shape==(2,62,2,6)
target=stable[ix[::-1]].sum(-1)
assert np.array_equal(target.sum(-1),maps['errors']) and target.sum()==139
raw=scores.mean(0)[ix]
bias=raw.mean((2,3))
separation=raw[:,:,0].mean(-1)-raw[:,:,1].mean(-1)
direction=target[:,:,1]-target[:,:,0]
draws=np.random.default_rng(20261213).integers(62,size=(10000,62))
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

out=dict(bias_direction=association(bias,direction),
         bias_size_errors=association(abs(bias),maps['errors']),
         separation_errors=association(separation,maps['errors']),
         bias_upper=association(bias,target[:,:,1]),
         bias_forearm=association(bias,target[:,:,0]),
         bias_size_mismatch=association(abs(bias),maps['mismatch']),
         mismatch_direction=association(maps['mismatch'],direction),
         bias_size_alignment_gain=association(abs(bias),maps['gain']))
print(out)
Path('/kaggle/working/direction.json').write_text(json.dumps(out,allow_nan=False,indent=2))

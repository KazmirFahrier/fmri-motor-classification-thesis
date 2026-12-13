"""Offline selective personalization. Train only on peers unseen by the same base fit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def file(name):
    path, = Path("/kaggle/input").rglob(name)
    return path

d=json.loads(file("prediction_recovery.json").read_text())
subjects=json.loads(file("summary.json").read_text())["subjects"]
x=np.load(file("projections.npy"))
df=pd.DataFrame(d["records"])
s=df.subject_id.map(subjects.index).to_numpy()
r=df.run_id.to_numpy()-1
t=df.event_start.to_numpy()-8
y=df.class_id.to_numpy()
assert len(df)==2976 and len(d["folds"])==30 and x.shape==(62,6,224)
assert (np.bincount(6*s+r)==8).all() and t.min()>=0 and t.max()<=208
trace=x[s[:,None],r[:,None],t[:,None]+np.arange(16)]
score=trace[:,3:11].mean(1)
personal=np.where(score>0,2,3)
windows=np.stack([trace[:,a:b].mean(1) for a,b in [(3,6),(6,9),(9,11)]],1)
pred=np.full((5,len(y)),-1)
prob=np.zeros(pred.shape)
for i,f in enumerate(d["folds"]):
    k=i//6
    j=np.array(f["val_idx"])
    assert not set(s[j]).intersection(s[f["train_idx"]])
    assert (pred[k,j]==-1).all()
    a=np.asarray(f["decision_scores"])
    b=a.argmax(1)
    assert np.array_equal(b,f["independent"])
    pred[k,j]=b
    margin=np.abs(a[:,2]-a[:,3])
    strength=np.abs(score[j])
    features=np.column_stack([margin,strength,b==2,r[j]==0,
        a[:,2:].max(1)-a[:,:2].max(1),windows[j]*np.sign(score[j,None]),
        trace[j,3:11].std(1),strength*(b==2),margin*(b==2)])
    conflict=(b>=2)&(personal[j]!=b)&(strength>0)
    for who in np.unique(s[j]):
        test=conflict&(s[j]==who)
        train=conflict&(s[j]!=who)&(y[j]>=2)
        if not test.any():
            continue
        assert not set(s[j[train]]).intersection(s[j[test]])
        target=personal[j[train]]==y[j[train]]
        if len(np.unique(target))==2:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
            model.fit(features[train],target)
            prob[k,j[test]]=model.predict_proba(features[test])[:,1]

assert (pred>=0).all()
arm=y>=2
bad=arm&(pred==(y^1)).all(0)
good=(pred==y).all(0)
possible=bad&(personal==y)
miss=bad&~possible
assert (bad.sum(),possible.sum(),miss.sum())==(139,92,47)
rng=np.random.default_rng(20261213)
weights=rng.multinomial(62,np.ones(62)/62,size=10000)/62
def ci(z):
    return [float(z.mean()),*np.quantile(weights@z,[.025,.975]).tolist()]
def avg(z,m):
    return np.bincount(s[m],weights=z[m],minlength=62)/np.bincount(s[m],minlength=62)
def gap(z):
    return avg(z,arm&(r==0))-avg(z,arm&(r>0))
out={}
for threshold in [.5,.8]:
    p=np.where(prob>threshold,personal,pred)
    delta=(p==y).mean(0)-(pred==y).mean(0)
    swap=(p==(y^1)).mean(0)
    result=dict(gap=ci(gap(swap)),gap_reduction=ci(gap((pred==(y^1)).mean(0)-swap)),
                overall=[float((a==y).mean()) for a in (pred,p)])
    for name,m in dict(arms=arm,first=arm&(r==0),later=arm&(r>0),upper=y==3,forearm=y==2).items():
        result[name]=dict(before=float((pred[:,m]==y[m]).mean()),after=float((p[:,m]==y[m]).mean()),
            gain=ci(avg(delta,m)),fixed_all=int((possible&m&(p==y).all(0)).sum()),
            fixed_any=int((possible&m&(p==y).any(0)).sum()),
            lost_any=int((good&m&(p!=y).any(0)).sum()),lost_all=int((good&m&(p!=y).all(0)).sum()),
            new_persistent=int((~bad&m&(p==(y^1)).all(0)).sum()),
            helped=int(((pred[:,m]!=y[m])&(p[:,m]==y[m])).sum()),
            hurt=int(((pred[:,m]==y[m])&(p[:,m]!=y[m])).sum()))
    out[str(threshold)]=result

lookup={(s[i],r[i],t[i]):i for i in range(len(y))}
mirror=np.array([lookup[a,b,208-c] for a,b,c in zip(s,r,t)])
assert np.array_equal(y[mirror],y)
signed=windows*(5-2*y[:,None])
ref=pd.read_csv(file("responses.csv")).set_index(["subject","run","start"])
for label,m in dict(unresolved=miss,possible=possible).items():
    idx=list(zip(df.subject_id[m],r[m]+1,t[m]+8))
    h=ref.loc[idx]
    np.testing.assert_allclose(h.observed_decoder,score[m]*(5-2*y[m]),atol=1e-6)
    out[label]=dict(n=int(m.sum()),participants=len(np.unique(s[m])),first=int((m&(r==0)).sum()),
        forearm=int((m&(y==2)).sum()),upper=int((m&(y==3)).sum()),
        mirror_correct=int(good[mirror[m]].sum()),mirror_persistent=int(bad[mirror[m]].sum()),
        mirror_personal_correct=int((personal[mirror[m]]==y[m]).sum()),
        positive_windows=(signed[m]>0).sum(0).tolist(),
        no_positive=int((signed[m]<=0).all(1).sum()),
        mean_signed=signed[m].mean(0).tolist(),positive_after_context=int((h.residual_decoder>0).sum()))
df["possible"]=possible
df["unresolved"]=miss
df["switches50"]=(prob>.5).sum(0)
df["switches80"]=(prob>.8).sum(0)
df[bad].to_csv("private_audit.csv",index=False)
Path("selective.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print("Verified 30 folds and 139 persistent swaps")

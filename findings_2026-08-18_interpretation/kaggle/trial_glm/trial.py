"""Single trial block estimates versus identical window controls."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="3"
from pathlib import Path
import json
import numpy as np
from scipy.stats import gamma
from scipy.ndimage import gaussian_filter
from sklearn.svm import SVC

root=Path("/kaggle/input")
d=json.loads(next(root.rglob("prediction_recovery.json")).read_text())
records=d["records"]
assert len(records)==2976 and len(d["folds"])==30
s=np.array([e["subject_id"] for e in records])
y=np.array([e["class_id"] for e in records])
r=np.array([e["run_id"] for e in records])
t=np.array([e["event_start"] for e in records])
people=np.unique(s)
assert len(people)==62
features={name:np.full((len(y),13824),np.nan,dtype="f") for name in ("window","glm")}
# Double gamma impulse convolved with a 16 second box at 1/8 second spacing.
sec=np.arange(0,32,.125)
pulse=gamma.pdf(sec,6)-gamma.pdf(sec,16)/6
response=np.convolve(pulse/pulse.sum(),np.ones(128))[::16]
conditions=[]
for sub in people:
    path,=root.rglob(sub+".npz")
    with np.load(path) as f:
        x=f["offset_0_length_16_sequence"]
        rec=json.loads(str(f["records_json"].item()))
        assert x.shape==(144,16,13824) and np.isfinite(x).all()
        assert np.array_equal(f["labels"],[e["class_id"] for e in rec])
    for run in range(1,7):
        ix=np.where((s==sub)&(r==run))[0]
        assert np.array_equal(np.bincount(y[ix]),[2]*4)
        trace=np.full((224,13824),np.nan,dtype="f")
        blocks={}
        for event,z in zip(rec,x):
            if event["run_id"]!=run:
                continue
            start=event["event_start"]
            assert event["subject_id"]==sub and start not in blocks and 8<=start<=216 and start%8==0
            blocks[start]=event["class_id"]
            dest=trace[start-8:start+8]
            valid=np.isfinite(dest[:,0])
            assert np.array_equal(dest[valid],z[valid])
            dest[:]=z
        assert len(blocks)==24 and np.isfinite(trace).all()
        assert [blocks[a] for a in t[ix]]==y[ix].tolist()
        starts=sorted(blocks)
        design=np.zeros((224,26))
        design[:,-2]=1
        design[:,-1]=np.linspace(-1,1,224)
        for j,start in enumerate(starts):
            col=design[start-8:,j]
            n=min(len(col),len(response))
            col[:n]=response[:n]
        assert np.linalg.matrix_rank(design)==26
        conditions.append(float(np.linalg.cond(design)))
        beta=np.linalg.pinv(design)[[starts.index(a) for a in t[ix]]]@trace
        window=trace[t[ix,None]-8+np.arange(3,11)]
        # Same scan centering and event time trend removal as the frozen control.
        times=t[ix].astype(float)
        times=(times-times.mean())/times.std()
        q,_=np.linalg.qr(times[:,None])
        def clean(a):
            a=(a-a.mean(0)).astype(float)
            return (a-q@(q.T@a)).astype("f")
        features["window"][ix]=np.stack([clean(a) for a in window.transpose(1,0,2)],1).mean(1)
        features["glm"][ix]=clean(beta.astype("f"))
    print("verified",sub,flush=True)
assert len(conditions)==372
for key in ("window","glm"):
    features[key+"_smooth"]=gaussian_filter(features[key].reshape(-1,24,24,24),
        sigma=(0,.65,.65,.65)).reshape(len(y),-1)
assert all(np.isfinite(a).all() for a in features.values())
shape=(5,len(y))
pred={k:np.full(shape,-1) for k in [*features,"frozen","blend"]}
control=[]
for i,f in enumerate(d["folds"]):
    tr,va=np.asarray(f["train_idx"]),np.asarray(f["val_idx"])
    seed=i//6
    assert not set(s[tr]).intersection(s[va]) and (pred["frozen"][seed,va]==-1).all()
    orig=np.array(f["decision_scores"])
    pred["frozen"][seed,va]=f["independent"]
    assert np.array_equal(orig.argmax(1),f["independent"])
    for key,b in features.items():
        mu=b[tr].mean(0,dtype=float).astype("f")
        sd=b[tr].std(0,dtype=float).astype("f")
        sd[sd<1e-8]=1
        train=((b[tr]-mu)/sd).astype(float)
        test=((b[va]-mu)/sd).astype(float)
        model=SVC(C=1e-4,kernel="precomputed",decision_function_shape="ovr",random_state=0)
        model.fit(train@train.T,y[tr])
        score=model.decision_function(test@train.T)
        pred[key][seed,va]=score.argmax(1)
        if key=="window":
            control.append(float((score.argmax(1)==y[va]).mean()))
        if key=="glm_smooth":
            pred["blend"][seed,va]=(.75*orig+.25*score).argmax(1)
    print("fold",i+1,flush=True)
assert all((p>=0).all() for p in pred.values())
frozen=pred["frozen"]
bad=((frozen==(y^1)).all(0))&(y>=2)
assert bad.sum()==139
rng=np.random.default_rng(20261214)
w=rng.multinomial(62,np.ones(62)/62,size=20000)/62
def ci(a):
    return [float(a.mean()),*np.percentile(w@a,[2.5,97.5]).tolist()]
report=dict(condition_range=[min(conditions),max(conditions)],window_fold_mean=np.mean(control),
            replay_pass=bool(abs(np.mean(control)-.8098)<.000051),results={})
for name,p in pred.items():
    ref={"glm":"window","glm_smooth":"window_smooth"}.get(name,"frozen")
    b=pred[ref]
    result=dict(reference=ref,seed_accuracy=(p==y).mean(1).tolist(),
        persistent_fixed=int((bad&(p==y).all(0)).sum()),
        always_correct_lost=int(((frozen==y).all(0)&(p!=y).all(0)).sum()),
        helped=int(((p==y)&(b!=y)).sum()),hurt=int(((p!=y)&(b==y)).sum()))
    for label,mask in dict(overall=y>=0,arms=y>=2,forearm=y==2,upper=y==3,
                           first=(y>=2)&(r==1),later=(y>=2)&(r>1)).items():
        def person(a):
            return np.array([(a[:,(s==who)&mask]==y[(s==who)&mask]).mean() for who in people])
        val=person(p)
        result[label]=dict(accuracy=ci(val),gain=ci(val-person(b)))
    report["results"][name]=result
Path("trial.json").write_text(json.dumps(report,allow_nan=False,indent=2))
print("control",np.mean(control),report["replay_pass"])

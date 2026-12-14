"""Task timing, prior movement, overlap and conditional decoding bounds."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import json
import gzip
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import map_coordinates
from scipy.linalg import solve

root=Path("/kaggle/input")
def one(pattern):
    p,=[p for p in root.rglob(pattern) if p.is_file()]
    return p

d=json.loads(one("prediction_recovery.json").read_text())
reg=json.loads(one("regional.json").read_text())["registration"]
atlas=nib.load(one("*HOCPA_desc-th25_dseg.nii*"))
labels=np.asarray(atlas.dataobj)
df=pd.DataFrame(d["records"])
assert len(df)==2976 and len(d["folds"])==30
subjects=sorted(df.subject_id.unique())
assert len(subjects)==62
s=df.subject_id.map(subjects.index).to_numpy()
y=df.class_id.to_numpy()
r=df.run_id.to_numpy()
t=df.event_start.to_numpy()
index={(e.subject_id,e.run_id,e.event_start):i for i,e in df.iterrows()}
session=requests.Session()
session.mount("https://",HTTPAdapter(max_retries=3))
flip=np.diag([-1.,-1.,1.,1.])
def masks(sub):
    url=f"https://s3.amazonaws.com/openneuro.org/ds004044/derivatives/fmriprep/{sub}/{sub}_ses-1_task-motor_run-1_space-T1w_desc-preproc_bold_denoised.nii.gz"
    with session.get(url,headers={"Range":"bytes=0-65535"},stream=True,timeout=60) as response:
        response.raise_for_status()
        with gzip.GzipFile(fileobj=response.raw) as f:
            h=nib.Nifti1Header.from_fileobj(f)
    cfg=reg[sub]
    assert cfg["dice"]>=.70
    transform=np.asarray(cfg["transform"])
    center=np.asarray(cfg["center"])
    a=transform[:9].reshape(3,3)
    vox=np.indices((24,24,24)).reshape(3,-1).T*(np.array(h.get_data_shape()[:3])-1)/23
    lps=nib.affines.apply_affine(flip@h.get_best_affine(),vox)
    ras=((lps-center-transform[9:])@np.linalg.inv(a).T+center)*[-1,-1,1]
    ijk=nib.affines.apply_affine(np.linalg.inv(atlas.affine),ras)
    code=map_coordinates(labels,ijk.T,order=0)
    return np.isin(code,[7,17,26])

rng=np.random.default_rng(20261213)
weights=rng.multinomial(62,np.ones(62)/62,size=20000)/62
def ci(a):
    a=np.asarray(a,float)
    assert a.shape==(62,) and np.isfinite(a).all()
    return [float(a.mean()),*np.percentile(weights@a,[2.5,97.5]).tolist()]
def unit(x):
    x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)

pred=np.full((5,len(y)),-1)
margin=np.zeros_like(pred,float)
for i,f in enumerate(d["folds"]):
    j=f["val_idx"]
    assert not set(s[j]).intersection(s[f["train_idx"]]) and (pred[i//6,j]<0).all()
    pred[i//6,j]=f["independent"]
    a=np.array(f["decision_scores"])
    margin[i//6,j]=a[:,2]-a[:,3]
assert (pred>=0).all()
arm=y>=2
swap=(pred==(y^1))&arm
assert swap.all(0).sum()==139 and swap.all(0)[r==1].sum()==39
def per(a,mask):
    return np.array([a[...,mask&(s==who)].mean() for who in range(62)])
def threshold(x,label):
    # Every distinct partition with fixed forearm orientation, including ties.
    cuts=np.r_[-np.inf,np.unique(x),0.]
    correct=((x[None,:]>cuts[:,None])==(label[None,:]==2)).sum(1)
    best=cuts[correct==correct.max()]
    return best[np.argmin(abs(best))]
vote=pred.copy()
cv=pred.copy()
oracle=pred.copy()
for k in range(5):
    for who in range(62):
        gate=(s==who)&(pred[k]>=2)
        eligible=gate&arm
        for mode,m in [(vote,0.),(oracle,threshold(margin[k,eligible],y[eligible]))]:
            mode[k,gate]=np.where(margin[k,gate]>m,2,3)
        for run in range(1,7):
            cal=eligible&(r!=run)
            test=gate&(r==run)
            cut=threshold(margin[k,cal],y[cal])
            cv[k,test]=np.where(margin[k,test]>cut,2,3)
assert (oracle==y).sum()>=(vote==y).sum()
out={}
for name,ok in [("frozen",pred==y),("vote",vote==y),("five_runs",cv==y),
                 ("oracle_threshold",oracle==y),("oracle_arm_swaps",(pred==y)|swap)]:
    out[name]={key:ci(per(ok,m)) for key,m in [("overall",y>=0),("arms",arm),
                ("first_arms",arm&(r==1)),("later_arms",arm&(r>1)),("run6_arms",arm&(r==6))]}
    out[name]["gain"]=ci(per(ok,arm)-per(pred==y,arm))

# Overlap and FIR curves use all movements, not the frozen score margins.
peaks=[]
curves=[]
overlap=[]
splits=[]
for who,sub in enumerate(subjects):
    roi=masks(sub)
    assert roi.sum()>20
    with np.load(one(sub+".npz")) as f:
        rec=json.loads(str(f["records_json"].item()))
        raw=f["offset_0_length_16_sequence"]
        assert raw.shape==(144,16,13824) and np.isfinite(raw).all()
        assert np.array_equal(f["labels"],[e["class_id"] for e in rec])
        x=raw[:,:,roi]
        del raw
    sched=np.full((6,29),12)
    bold=np.full((6,224,roi.sum()),np.nan,dtype="f")
    design=np.zeros((6,224,192))
    for e,z in zip(rec,x):
        run,b,c=e["run_id"]-1,e["event_start"]//8,e["class_id"]
        assert e["subject_id"]==sub and sched[run,b]==12
        sched[run,b]=c
        if c<4:
            assert y[index[sub,run+1,b*8]]==c
        dest=bold[run,8*b-8:8*b+8]
        valid=np.isfinite(dest[:,0])
        assert np.array_equal(dest[valid],z[valid])
        dest[:]=z
        design[run,8*b-8:8*b+8,16*c:16*c+16]=np.eye(16)
    assert np.isfinite(bold).all() and np.array_equal(sched,sched[:,::-1])
    assert all(list(np.bincount(a))==[2]*12+[5] for a in sched)
    bold-=bold.mean(1,keepdims=True)
    design-=design.mean(1,keepdims=True)
    timecourse=bold.mean(2)
    def fir(sel):
        z=design[sel].reshape(-1,192)
        response=solve(z.T@z+np.eye(192),z.T@timecourse[sel].ravel(),assume_a="pos")
        return response.reshape(12,16)[2:4].mean(0)
    h=np.stack([fir(slice(None)),fir([0,2,4]),fir([1,3,5]),fir([0]),fir([1,2,3,4,5])])
    peaks.append(2*(1+h[:,1:12].argmax(1)))
    curves.append(h)
    maps=np.array([[bold[j,8*b-5:8*b+3].mean(0) for c in (2,3)
                    for b in np.flatnonzero(a==c)] for j,a in enumerate(sched)])
    maps=maps.reshape(6,2,2,-1).mean(2)
    maps-=np.array([[bold[j,8*b-5:8*b+3].mean(0) for b in np.flatnonzero(a<4)]
                    for j,a in enumerate(sched)]).mean(1)[:,None,:]
    z=unit(maps)
    sim=np.einsum("iav,jbv->ijab",z,z)[~np.eye(6,dtype=bool)]
    same=(sim[:,0,0].mean()+sim[:,1,1].mean())/2
    other=(sim[:,0,1].mean()+sim[:,1,0].mean())/2
    diff=unit(maps[:,0]-maps[:,1])
    consistency=(diff@diff.T)[~np.eye(6,dtype=bool)].mean()
    overlap.append([same,other,same-other,consistency])
    print("verified",sub,flush=True)

p=np.asarray(peaks)
h=np.asarray(curves)
def corr(a,b):
    def center(v):
        w=weights@v
        return v[None,:]-w[:,None]
    x,z=center(a),center(b)
    boot=(weights*x*z).sum(1)/np.sqrt((weights*x*x).sum(1)*(weights*z*z).sum(1))
    return [np.corrcoef(a,b)[0,1],*np.nanpercentile(boot,[2.5,97.5])]
out["timing"]=dict(peak_quartiles=np.percentile(p[:,0],[25,50,75]).tolist(),
    split_corr=corr(p[:,1],p[:,2]),split_abs_seconds=ci(abs(p[:,1]-p[:,2])),
    first_minus_later=ci(p[:,3]-p[:,4]),mean_arm_curve=h[:,0].mean(0).tolist(),
    boundary=int(np.isin(p[:,0],[2,22]).sum()))
out["overlap"]=dict(zip(["same","other","specificity","contrast"],map(ci,np.array(overlap).T)))
# Use archived crossfit projections. Within the first 16 s the only modeled
# context is the preceding event. No current label enters the sign decision.
g=pd.read_csv(one("responses.csv"))
assert len(g)==1488 and g.persistent.sum()==139
idx=np.array([index[a,b,c] for a,b,c in zip(g.subject,g.run,g.start)])
assert len(set(idx))==1488 and np.array_equal(y[idx],g.arm)
proj=np.load(one("projections.npy"))
assert json.loads(one("summary.json").read_text())["subjects"]==subjects
raw=proj[s[idx,None],r[idx,None]-1,t[idx,None]-8+np.arange(16)]
sign=(5-2*y[idx])[:,None]
np.testing.assert_allclose(raw*sign,g[["observed"+str(i) for i in range(16)]],atol=1e-5)
context=g[["context"+str(i) for i in range(8)]].to_numpy()*sign
# The next scheduled event is never used in this diagnostic.
out["preceding"]={}
for end in [8,11]:
    baseline=raw[:,3:end].mean(1)
    adjusted=baseline-context[:,3:8].sum(1)/(end-3)
    ok=(baseline*sign[:,0]>0)
    after=(adjusted*sign[:,0]>0)
    def agg(z,m):
        return z[m].groupby(g.subject[m]).mean().to_numpy()
    delta=pd.Series(after.astype(float)-ok.astype(float))
    allrows=g.run>0
    out["preceding"][str(end)]=dict(before=ci(agg(pd.Series(ok),allrows)),
        after=ci(agg(pd.Series(after),allrows)),gain=ci(agg(delta,allrows)),
        first_gain=ci(agg(delta,g.run==1)),later_gain=ci(agg(delta,g.run>1)),
        gap_change=ci(agg(delta,g.run==1)-agg(delta,g.run>1)),
        persistent_help=int((after&~ok&(g.persistent==1)).sum()),
        persistent_hurt=int((~after&ok&(g.persistent==1)).sum()))
Path("variability.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print("Verified 62 participants, 372 schedules, 30 subject folds")

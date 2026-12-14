"""Exploratory motor network comparisons. All decoding is binary, not four class."""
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
    vox=np.indices((32,32,32)).reshape(3,-1).T*(np.array(h.get_data_shape()[:3])-1)/31
    lps=nib.affines.apply_affine(flip@h.get_best_affine(),vox)
    ras=((lps-center-transform[9:])@np.linalg.inv(a).T+center)*[-1,-1,1]
    ijk=nib.affines.apply_affine(np.linalg.inv(atlas.affine),ras)
    code=map_coordinates(labels,ijk.T,order=0)
    return [(code==lab)&side for side in (ras[:,0]<0,ras[:,0]>0) for lab in [7,17,26]]

series=np.full((len(y),8,6),np.nan)
pattern=np.empty((len(y),32768),dtype="f")
counts=[]
for sub in subjects:
    roi=masks(sub)
    counts.append([int(m.sum()) for m in roi])
    assert min(counts[-1])>=2,counts[-1]
    with np.load(one(sub+".npz")) as f:
        rec=json.loads(str(f["records_json"].item()))
        ix=np.array([index[e["subject_id"],e["run_id"],e["event_start"]] for e in rec])
        assert len(set(ix))==48 and (df.subject_id.iloc[ix]==sub).all()
        assert np.array_equal(y[ix],f["labels"])
        x=f["sigma1p4_offset_3_length_8_sequence"]
        assert x.shape==(48,8,32768) and np.isfinite(x).all()
        series[ix]=np.stack([x[:,:,m].mean(2) for m in roi],axis=-1)
        pattern[ix]=x.mean(1)
    print("verified",sub,counts[-1],flush=True)
assert np.isfinite(series).all()
for run in np.unique(6*s+r):
    j=np.where(6*s+r==run)[0]
    assert np.array_equal(np.bincount(y[j]),[2]*4)
    pattern[j]-=pattern[j].mean(0)
arm=y>=2
ids=np.where(arm)[0]
def compact(a):
    return a[arm]
N=len(ids)
assert N==1488
def norm(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-10)
def kernel(a):
    z=norm(a.astype("f"))
    return (z@z.T).astype(float)
K=kernel(compact(pattern))
del pattern
u,v=np.triu_indices(6,1)
def edges(x):
    z=norm(x-x.mean(1,keepdims=True))
    return np.arctanh(np.clip((z[:,:,u]*z[:,:,v]).sum(1),-.999,.999))
time=np.arange(8)-3.5
signal=compact(series)
detrended=signal-time[None,:,None]*(signal*time[None,:,None]).sum(1,keepdims=True)/(time@time)
E=edges(detrended)
D=edges(np.diff(signal,axis=1))
groups={"motor_sensory":[(0,1),(3,4)],"interhemispheric":[(0,3),(1,4),(2,5)],
        "motor_SMA":[(0,2),(3,5)]}
rng=np.random.default_rng(20261213)
weights=rng.multinomial(62,np.ones(62)/62,size=20000)/62
def ci(values):
    return [float(values.mean()),*np.percentile(weights@values,[2.5,97.5]).tolist()]
def people(values,mask=arm):
    return np.array([values[compact(mask)&(compact(s)==i)].mean() for i in range(62)])
out={"minimum_voxels":np.min(counts,axis=0).tolist(),"groups":{}}
features={"edges":E,"differences":D}
for name,links in groups.items():
    cols=[i for i,pair in enumerate(zip(u,v)) if pair in links]
    features[name]=E[:,cols]
    out["groups"][name]={}
    for kind,a in [("linear",E),("differences",D)]:
        mean=a[:,cols].mean(1)
        fore=people(mean,y==2)
        upper=people(mean,y==3)
        out["groups"][name][kind]=[float(fore.mean()),float(upper.mean()),*ci(fore-upper)]
# Fixed kernel ridge penalty and 90:10 mixture, no threshold search.
pred={k:np.full((5,N),-1) for k in ["activation",*features,"combined","combined_diff"]}
old=np.full((5,len(y)),-1)
for i,f in enumerate(d["folds"]):
    seed=i//6
    tr,te=[np.flatnonzero(np.isin(ids,f[key])) for key in ["train_idx","val_idx"]]
    assert len(tr)+len(te)==N and not set(s[ids[tr]]).intersection(s[ids[te]])
    assert (old[seed,f["val_idx"]]==-1).all()
    old[seed,f["val_idx"]]=f["independent"]
    def blocks(mat):
        return mat[np.ix_(tr,tr)],mat[np.ix_(te,tr)]
    kernels={"activation":blocks(K)}
    for name,a in features.items():
        b=(a-a[tr].mean(0))/np.maximum(a[tr].std(0),1e-8)
        kernels[name]=blocks(kernel(b))
    for name,key in [("combined","edges"),("combined_diff","differences")]:
        kernels[name]=tuple(.9*a+.1*b for a,b in zip(kernels["activation"],kernels[key]))
    for name,(train,test) in kernels.items():
        alpha=solve(train+np.eye(len(tr)),2*y[ids[tr]]-5,assume_a="pos")
        pred[name][seed,te]=2+(test@alpha>0).astype(int)
assert (old>=0).all() and all((a>=2).all() for a in pred.values())
persistent=arm&(old==(y^1)).all(0)
assert persistent.sum()==139
audit=pd.read_csv(one("private_audit.csv"))
unresolved=np.zeros(len(y),bool)
for e in audit.itertuples():
    j=index[e.subject_id,e.run_id,e.event_start]
    assert persistent[j]
    unresolved[j]=e.unresolved
mirror=np.array([index[sub,run,224-start] for sub,run,start in zip(df.subject_id,r,t)])
assert np.array_equal(y[mirror],y)
target=unresolved&(old==y).all(0)[mirror]
assert target.sum()==26 and unresolved.sum()==47
base=pred["activation"]==compact(y)
out["models"]={}
for name,a in pred.items():
    ok=a==compact(y)
    diff=ok.mean(0)-base.mean(0)
    result=dict(accuracy=ci(people(ok.mean(0))),gain=ci(people(diff)),
                seeds=ok.mean(1).tolist(),first_gain=ci(people(diff,r==1)),
                later_gain=ci(people(diff,r!=1)),forearm=ci(people(ok.mean(0),y==2)),
                upper=ci(people(ok.mean(0),y==3)))
    for tag,m in [("target",target),("mirror",target[mirror]),("persistent",persistent)]:
        b=compact(m)
        result[tag]=dict(always=int(ok[:,b].all(0).sum()),never=int((~ok[:,b]).all(0).sum()),
                         decisions=int(ok[:,b].sum()),helped=int((ok[:,b]&~base[:,b]).sum()),
                         hurt=int((base[:,b]&~ok[:,b]).sum()))
    out["models"][name]=result
Path("networks.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print("Verified 62 participants, 372 runs, 30 folds, 26 target pairs")

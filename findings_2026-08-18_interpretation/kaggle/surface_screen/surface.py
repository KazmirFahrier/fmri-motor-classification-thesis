"""Approximate surface screen with registered anatomy and volume controls."""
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
def geometry(sub):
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
    def project(world):
        lps=(world*[-1, -1, 1]-center)@a.T+center+transform[9:]
        native=nib.affines.apply_affine(np.linalg.inv(flip@h.get_best_affine()),lps)
        return native*31/(np.array(h.get_data_shape()[:3])-1)
    return project

from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from sklearn.svm import SVC
from tempfile import TemporaryDirectory
import hashlib
import time

def fetch(sub,side,name):
    leaf=f"{sub}.{side}.{name}.native.surf.gii"
    url=f"https://s3.amazonaws.com/openneuro.org/ds004044/derivatives/ciftify/{sub}/native/{leaf}"
    for attempt in range(4):
        try:
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/leaf
                res=requests.get(url,timeout=90)
                res.raise_for_status()
                path.write_bytes(res.content)
                obj=nib.load(path)
                xyz,faces=obj.agg_data()
                assert np.isfinite(xyz).all() and xyz.shape[1]==3
                return xyz,faces,hashlib.sha256(res.content).hexdigest()
        except Exception:
            if attempt==3:
                raise
            time.sleep(2)

# Fixed nearly uniform sphere sampling, independent of subject order or labels.
n=8192
j=np.arange(n)+.5
z=1-2*j/n
phi=np.pi*(3-np.sqrt(5))*j
sphere=np.column_stack([np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z])
def mesh(sub):
    coords=[]
    hashes=[]
    gaps=[]
    for side in ("L","R"):
        mid,faces,mhash=fetch(sub,side,"midthickness")
        regxyz,tri,shash=fetch(sub,side,"sphere.MSMSulc")
        assert mid.shape==regxyz.shape and np.array_equal(faces,tri)
        assert np.median(mid[:,0])*(-1 if side=="L" else 1)>0
        radius=np.linalg.norm(regxyz,axis=1)
        assert radius.min()>0
        distance,idx=cKDTree(regxyz/radius[:,None]).query(sphere)
        coords.append(mid[idx])
        hashes.extend([mhash,shash])
        gaps.append(float(distance.max()))
    return np.vstack(coords),hashes,max(gaps)

def sample(maps,points):
    return np.stack([map_coordinates(x,points.T,order=1,mode="constant",cval=0.) for x in maps])
ijk=np.argwhere(labels[::2,::2,::2]>0)*2
world=nib.affines.apply_affine(atlas.affine,ijk)
motor_grid=np.isin(labels[tuple(ijk.T)],[7,17,26])
def empty(k):
    return np.full((len(s),k),np.nan,dtype="f")
volume=empty(32768)
surface=empty(2*n)
grid=empty(len(ijk))
anatomy=[]
qc=[]
digests=[]
with ThreadPoolExecutor(5) as pool:
    futures={sub:pool.submit(mesh,sub) for sub in subjects}
    for sub in subjects:
        mid,hashes,gap=futures[sub].result()
        project=geometry(sub)
        pts=project(mid)
        inside=((pts>=0)&(pts<=31)).all(1)
        assert inside.mean()>.90,inside.mean()
        anatomy.append(mid)
        digests.extend(hashes)
        with np.load(one(sub+".npz")) as f:
            rec=json.loads(str(f["records_json"].item()))
            ix=np.array([index[e["subject_id"],e["run_id"],e["event_start"]] for e in rec])
            assert len(set(ix))==48 and (s[ix]==subjects.index(sub)).all()
            assert np.array_equal(y[ix],f["labels"])
            x=f["sigma1p4_offset_3_length_8_sequence"].mean(1)
        for run in range(1,7):
            ii=np.where(r[ix]==run)[0]
            ii=ii[np.argsort(t[ix[ii]])]
            assert len(ii)==8 and np.array_equal(np.bincount(y[ix[ii]]),[2]*4)
            q=np.column_stack([np.ones(8),t[ix[ii]]])
            volume[ix[ii]]=x[ii]-q@np.linalg.lstsq(q,x[ii],rcond=None)[0]
        maps=volume[ix].reshape(-1,32,32,32)
        surface[ix]=sample(maps,pts)
        grid[ix]=sample(maps,project(world))
        qc.append([inside.mean(),gap,reg[sub]["dice"]])
        print("verified",sub,qc[-1],flush=True)
assert all(np.isfinite(a).all() for a in [surface,grid,volume])
anatomy=np.array(anatomy)
pred={name:np.full((5,len(y)),-1) for name in ("volume","grid","grid_motor","surface","surface_motor","frozen","blend")}
sizes=[]
for i,f in enumerate(d["folds"]):
    seed=i//6
    tr,va=np.array(f["train_idx"]),np.array(f["val_idx"])
    assert not set(s[tr]).intersection(s[va]) and (pred["frozen"][seed,va]<0).all()
    train_mid=anatomy[np.unique(s[tr])].mean(0)
    loc=nib.affines.apply_affine(np.linalg.inv(atlas.affine),train_mid)
    motor=np.isin(map_coordinates(labels,loc.T,order=0),[7,17,26])
    sizes.append(int(motor.sum()))
    assert motor.sum()>100
    original=np.asarray(f["decision_scores"])
    pred["frozen"][seed,va]=f["independent"]
    for name,b in [("volume",volume),("grid",grid),("grid_motor",grid[:,motor_grid]),
                   ("surface",surface),("surface_motor",surface[:,motor])]:
        mu=b[tr].mean(0,dtype=float)
        sd=b[tr].std(0,dtype=float)
        sd[sd<1e-8]=1
        train=(b[tr]-mu)/sd
        test=(b[va]-mu)/sd
        # Keep regularization comparable across different feature counts.
        model=SVC(C=1e-4*32768/b.shape[1],kernel="precomputed",random_state=0)
        model.fit(train@train.T,y[tr])
        scores=model.decision_function(test@train.T)
        pred[name][seed,va]=scores.argmax(1)
        if name=="surface":
            pred["blend"][seed,va]=(.75*original+.25*scores).argmax(1)
    print("fold",i+1,flush=True)

assert all((a>=0).all() for a in pred.values())
frozen=pred["frozen"]
bad=(frozen==(y^1)).all(0)&(y>=2)
assert bad.sum()==139
rng=np.random.default_rng(20261214)
w=rng.multinomial(62,np.ones(62)/62,size=20000)/62
def ci(a):
    return [float(a.mean()),*np.percentile(w@a,[2.5,97.5]).tolist()]
out=dict(mesh_digest=hashlib.sha256("".join(digests).encode()).hexdigest(),
         minimum_coverage=min(a[0] for a in qc),max_sphere_gap=max(a[1] for a in qc),
         min_dice=min(a[2] for a in qc),surface_motor_range=[min(sizes),max(sizes)],
         grid_motor=int(motor_grid.sum()),grid_count=len(ijk),results={})
for name,a in pred.items():
    ref={"surface":"grid","surface_motor":"grid_motor","blend":"frozen","volume":"frozen"}.get(name,"volume")
    res=dict(reference=ref,fixed=int((bad&(a==y).all(0)).sum()),
             lost=int(((frozen==y).all(0)&(a!=y).all(0)).sum()),seeds=(a==y).mean(1).tolist())
    for k,mask in dict(overall=y>=0,arms=y>=2,upper=y==3,forearm=y==2,first=(r==1)&(y>=2)).items():
        def per(b):
            return np.array([(b[:,m]==y[m]).mean() for m in [mask&(s==j) for j in range(62)]])
        val=per(a)
        res[k]=dict(accuracy=ci(val),gain=ci(val-per(pred[ref])),vs_volume=ci(val-per(pred["volume"])))
    out["results"][name]=res
Path("surface.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print("complete")

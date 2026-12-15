"""Source only supervised temporal filter learning on two independent datasets."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
import nibabel as nib
import numpy as np
import pandas as pd
import requests

base="https://s3.amazonaws.com/openneuro.org/"
def get(key):
    for i in range(4):
        try:
            res=requests.get(base+key,timeout=90)
            res.raise_for_status()
            return res.content
        except Exception:
            if i==3:
                raise
            time.sleep(2)
def tsv(key):
    return pd.read_csv(io.BytesIO(get(key)),sep="\t")
def locate(sub):
    root=ET.fromstring(get("?list-type=2&prefix=ds005366/"+sub+"/"))
    paths=sorted(e.text for e in root.findall(".//{*}Key") if "task-Motor3Class_" in e.text and e.text.endswith("_bold.nii"))
    return paths[0] if paths else None
a=tsv("ds000114/participants.tsv").participant_id.tolist()
jobs=[f"ds000114/{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-fingerfootlips_bold.nii.gz"
      for sub in a for ses in ["test","retest"]]
def extract(job):
    i,key=job
    src=key.split("/")[0]
    prefix="ds000114/task-fingerfootlips" if src=="ds000114" else key.split("_bold.nii")[0]
    meta=json.loads(get(prefix+"_bold.json"))
    tr=meta["RepetitionTime"]
    ev=tsv(prefix+"_events.tsv")
    lab=ev.trial_type.str.lower().to_numpy()
    assert set(lab)==({"finger","foot","lips"} if src=="ds000114" else {"rest","move","imagine"})
    path=Path("/tmp")/key.split("/")[-1]
    for attempt in range(4):
        try:
            digest=hashlib.sha256()
            with requests.get(base+key,stream=True,timeout=120) as res,path.open("wb") as f:
                res.raise_for_status()
                for block in res.iter_content(1024*1024):
                    digest.update(block)
                    f.write(block)
            img=nib.load(path)
            nt=img.shape[3]
            stride=3
            x=np.asarray(img.dataobj[::stride,::stride,::stride,:],dtype="f").reshape(-1,nt)
            break
        except Exception:
            if attempt==3:
                raise
            time.sleep(2)
    path.unlink()
    return x,img.shape[:3],img.affine,tr,ev,lab,digest.hexdigest()
"""Session one training, session two testing. No event order inputs."""
from scipy.ndimage import map_coordinates
assert len(a)==10 and len(jobs)==20
results=[]
hashes=[]
def sample(scan,coords):
    x,shape,aff,tr,events,lab,digest=scan
    nt=x.shape[1]
    frame=(events.onset.to_numpy()[:,None]+np.arange(6,22,2))/tr
    assert frame.max()<=nt-1 and frame.min()>=0
    n=frame.astype(int)
    z=x[:,n]*(1-(frame-n))+x[:,np.minimum(n+1,nt-1)]*(frame-n)
    dims=tuple((np.array(shape)+2)//3)
    data=z.reshape(*dims,-1)
    return np.stack([map_coordinates(v,coords,order=1) for v in np.moveaxis(data,-1,0)]).reshape(15,8,-1)

def kernel_views(z,mask):
    x=z[:,:,mask.ravel()]
    x=(x-x.mean((0,1)))/np.maximum(x.std((0,1)),1e-5)
    # Compare coarse spatial pooling with values before pooling.
    avg=x.mean(1)
    ids=np.full(mask.size,-1)
    ids[mask.ravel()]=np.arange(mask.sum())
    grid=ids.reshape(mask.shape)
    edges=[]
    for axis in range(3):
        q=np.moveaxis(grid,axis,0)
        i,j=q[:-1],q[1:]
        valid=(i>=0)&(j>=0)
        edges.append(avg[:,i[valid]]-avg[:,j[valid]])
    cells=np.indices(mask.shape).reshape(3,-1)[:,mask.ravel()]//3
    parcels=np.unique(cells.T,axis=0,return_inverse=True)[1].ravel()
    coarse=np.stack([x[:,:,parcels==k].mean(2) for k in range(parcels.max()+1)],axis=2)
    return dict(pooled=coarse.mean(1),curve=coarse,map=avg,time_map=x,
                gradient=np.concatenate(edges,axis=1))

for i in range(10):
    train,test=[extract((j,jobs[j])) for j in [2*i,2*i+1]]
    hashes.extend([train[-1],test[-1]])
    dims=tuple((np.array(train[1])+2)//3)
    coords=np.indices(dims).reshape(3,-1).astype(float)
    target=nib.affines.apply_affine(np.linalg.inv(test[2])@train[2],coords.T*3).T/3
    raw=train[0]
    mask=((raw.mean(1)>.25*np.percentile(raw.mean(1),99))&(raw.std(1)>0)).reshape(dims)
    assert mask.sum()>50
    z1=sample(train,coords)
    z2=sample(test,target)
    assert np.isfinite(z1).all() and np.isfinite(z2).all()
    A,B=kernel_views(z1,mask),kernel_views(z2,mask)
    labels,truth=train[5],test[5]
    assert len(labels)==len(truth)==15
    classes=np.array(sorted(set(labels)))
    scores=dict(order=float((labels==truth).mean()))
    for key in A:
        x=A[key].reshape(15,-1)
        v=B[key].reshape(15,-1)
        mu=x.mean(0)
        x=x-mu
        gram=x@x.T
        alpha=np.linalg.solve(gram+np.eye(15)*np.trace(gram)/15,
                              (labels[:,None]==classes).astype(float)-1/3)
        prediction=classes[((v-mu)@x.T@alpha).argmax(1)]
        scores[key]=float((prediction==truth).mean())
    results.append(scores)
    print("verified sessions",i+1,flush=True)
w=np.random.default_rng(20261215).multinomial(10,np.ones(10)/10,size=20000)/10
def summary(z):
    return dict(mean=float(z.mean()),ci=np.quantile(w@z,[.025,.975]).tolist())
accuracy={key:np.array([r[key] for r in results]) for key in results[0]}
report=dict(n=10,events=150,digest=hashlib.sha256("".join(hashes).encode()).hexdigest(),
            scores={k:dict(accuracy=summary(z),vs_pooled=summary(z-accuracy["pooled"]),
                           vs_map=summary(z-accuracy["map"])) for k,z in accuracy.items()})
Path("retest.json").write_text(json.dumps(report,indent=2,allow_nan=False))

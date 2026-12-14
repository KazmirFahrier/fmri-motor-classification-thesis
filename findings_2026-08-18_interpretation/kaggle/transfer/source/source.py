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
table=tsv("ds005366/subject_task_matrix.tsv")
b=table.loc[table.Motor3Class==1,"subject"].tolist()
assert len(a)==10 and len(b)==14
jobs=[f"ds000114/{sub}/ses-{ses}/func/{sub}_ses-{ses}_task-fingerfootlips_bold.nii.gz"
      for sub in a for ses in ["test","retest"]]
with ThreadPoolExecutor(4) as pool:
    jobs+=list(pool.map(locate,b))
assert all(jobs)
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
    avg=x.mean(1)
    x=x[(avg>.25*np.percentile(avg,99))&(x.std(1)>0)]
    assert len(x)>50 and np.isfinite(x).all()
    x=(x-x.mean(1,keepdims=True))/x.std(1,keepdims=True)
    x-=x.mean(0)
    frame=(ev.onset.to_numpy()[:,None]+np.arange(6,22,2))/tr
    keep=(frame[:,-1]<=nt-1)&(frame[:,0]>=0)
    frame,lab=frame[keep],lab[keep]
    assert len(set(lab))==3 and len(lab)>=9
    n=frame.astype(int)
    z=x[:,n]*(1-(frame-n))+x[:,np.minimum(n+1,nt-1)]*(frame-n)
    z-=z.mean(1,keepdims=True)
    # Spatial inner products yield time by time scatter without cross subject registration.
    total=np.einsum("vnt,vnu->tu",z,z)
    def between(labels):
        centers=np.stack([z[:,labels==c].mean(1)*np.sqrt((labels==c).sum()) for c in sorted(set(labels))],1)
        return np.einsum("vnt,vnu->tu",centers,centers)/np.trace(total)
    rng=np.random.default_rng(20261214+i)
    print("verified",src,i,len(lab),tr,flush=True)
    return src,key.split("/")[1],len(lab),digest.hexdigest(),np.stack(
        [between(lab),between(rng.permutation(lab)),total/np.trace(total)])
with ThreadPoolExecutor(3) as pool:
    data=list(pool.map(extract,enumerate(jobs)))
def learn(mat,idx):
    from scipy.linalg import eigh
    # Maximize between condition variance with regularized total variance.
    _,v=eigh(mat[idx],mat[2]+.1*np.eye(8))
    w=v[:,-1]
    if w.sum()<0:
        w=-w
    return (w/np.linalg.norm(w)).tolist()
out={}
matrices=[]
for src in ["ds000114","ds005366"]:
    subset=[row for row in data if row[0]==src]
    people=set(row[1] for row in subset)
    mat=np.mean([np.mean([row[4] for row in subset if row[1]==p],0) for p in sorted(people)],0)
    matrices.append(mat)
    out[src]=dict(subjects=len(people),scans=len(subset),blocks=sum(row[2] for row in subset),
                  weights=learn(mat,0),shuffled=learn(mat,1))
out["pooled"]=dict(weights=learn(np.mean(matrices,0),0),shuffled=learn(np.mean(matrices,0),1))
out["digest"]=hashlib.sha256("".join(row[3] for row in data).encode()).hexdigest()
Path("filters.json").write_text(json.dumps(out,indent=2,allow_nan=False))

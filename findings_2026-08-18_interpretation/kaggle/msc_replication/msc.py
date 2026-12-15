"""External mechanism study, not a replication of the four class models."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import csv, hashlib, json, time, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates
from scipy.stats import binomtest

url="https://s3.amazonaws.com/openneuro.org/ds000224/"
classes=["LHand","RHand","LFoot","RFoot","Tongue"]

def fetch(key):
    for attempt in range(5):
        try:
            r=requests.get(url+key,timeout=120)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt==4:
                raise
            time.sleep(2**attempt)

def rows(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines(),delimiter="\t"))

tr=float(json.loads(fetch("task-motor_bold.json"))["RepetitionTime"])
subjects=[r["participant_id"] for r in rows(fetch("participants.tsv"))]
assert len(set(subjects))==len(subjects)==10 and tr==2.2
def read_scan(job):
    sub,s=job
    ses=f"ses-func{s:02d}"
    prefix=f"{sub}/{ses}/func/{sub}_{ses}_task-motor_run-01"
    events=fetch(prefix+"_events.tsv")
    table=rows(events)
    labels=np.array([classes.index(r["trial_type"]) for r in table])
    assert np.array_equal(np.bincount(labels),[2]*5)
    t=(np.array([float(r["onset"]) for r in table])[:,None]+np.arange(6,22,2))/tr
    raw=fetch(prefix+"_bold.nii.gz")
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)/"scan.nii.gz"
        p.write_bytes(raw)
        image=nib.load(p)
        volume=image.get_fdata(dtype=np.float32)
        assert np.isfinite(volume).all() and t.min()>=0 and t.max()<=volume.shape[3]-1
        # Smoothly varying amplitude proxy, not a measurement of limb motion.
        frame_change=np.sqrt(np.mean(np.diff(volume,axis=3)**2,axis=(0,1,2)))
        frame_change=np.r_[frame_change[0],frame_change]
        return (volume,image.affine,t,labels,frame_change,
                hashlib.sha256(events+raw).hexdigest())

def standard(x):
    return (x-x.mean(0))/np.maximum(x.std(0),1e-6)

def session(scan,world,mask):
    volume,aff,t,labels,change,digest=scan
    coordinates=nib.affines.apply_affine(np.linalg.inv(aff),world).T
    x=np.stack([map_coordinates(v,coordinates,order=1) for v in np.moveaxis(volume,-1,0)])
    n=t.astype(int)
    z=standard(x[:,mask])
    data=z[n]+(t-n)[:,:,None]*(z[np.minimum(n+1,len(z)-1)]-z[n])
    time=t[:,0]-t[:,0].mean()
    design=np.stack([np.ones(len(time)),time],1)
    residual=np.eye(len(time))-design@np.linalg.pinv(design)
    data=(residual@data.reshape(10,-1)).reshape(data.shape)
    a=change[n]+(t-n)*(change[np.minimum(n+1,len(change)-1)]-change[n])
    return data,labels,standard(a),digest

def predict(x,y):
    x=x.reshape(100,-1).astype(float)
    x-=x[:50].mean(0)
    k=x[:50]@x[:50].T
    alpha=np.linalg.solve(k+np.eye(50)*np.trace(k)/50,np.eye(5)[y]-.2)
    return x[50:]@x[:50].T@alpha

def revise(scores):
    out=scores.argmax(1)
    gap=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
    for start in range(0,50,10):
        row=np.arange(start,start+10)
        j=row[np.argmin(gap[row])]
        need=2-np.bincount(out[row[row!=j]],minlength=5)
        if np.all(need>=0):
            out[j]=need.argmax()
    return out

all_pred=[]
truth=[]
digests=[]
for person in subjects:
    with ThreadPoolExecutor(3) as pool:
        scans=list(pool.map(read_scan,[(person,i) for i in range(1,11)]))
    raw,aff=scans[0][:2]
    dims=raw[::2,::2,::2,0].shape
    vox=np.indices(dims).reshape(3,-1).T
    world=nib.affines.apply_affine(aff,vox*2)
    ref=raw[::2,::2,::2].mean(-1).ravel()
    mask=ref>.25*np.percentile(ref,99)
    assert mask.sum()>100
    sessions=[session(scan,world,mask) for scan in scans]
    del scans,raw
    x,y,dv=[np.concatenate([s[j] for s in sessions]) for j in range(3)]
    digests.extend(s[3] for s in sessions)
    cells=np.unique(vox[mask]//3,axis=0,return_inverse=True)[1].ravel()
    mean=x.mean(1)
    pooled=np.stack([mean[:,cells==k].mean(1) for k in range(cells.max()+1)],1)
    order=np.stack([np.bincount(col,minlength=5).argmax() for col in y[:50].reshape(5,10).T])
    scores={k:predict(z,y[:50]) for k,z in dict(pooled=pooled,map=mean,sequence=x,change=dv).items()}
    pred={k:v.argmax(1) for k,v in scores.items()}
    pred.update(count=revise(scores["map"]),order=np.tile(order,5))
    all_pred.append(pred)
    truth.append(y[50:])
    print("verified sessions",10*len(truth),flush=True)

y=np.stack(truth)
pred={k:np.stack([d[k] for d in all_pred]) for k in all_pred[0]}
acc={k:(p==y).mean(1) for k,p in pred.items()}
rng=np.random.default_rng(20261215)
weights=rng.multinomial(10,np.ones(10)/10,size=50000)/10
def summary(v):
    return dict(mean=float(v.mean()),ci=np.quantile(weights@v,[.025,.975]).tolist())
def contrast(a,b):
    diff=acc[a]-acc[b]
    net=np.rint(diff*50).astype(int)
    signs=2*((np.arange(1024)[:,None]>>np.arange(10))&1)-1
    return dict(**summary(diff),swap_p=float(np.mean(np.abs(signs@net)>=abs(net.sum()))),
                better=int((net>0).sum()),worse=int((net<0).sum()),
                fixed=int(((pred[a]==y)&(pred[b]!=y)).sum()),
                lost=int(((pred[a]!=y)&(pred[b]==y)).sum()))
tests=dict(map_vs_pooled=contrast("map","pooled"),count_vs_map=contrast("count","map"))
lo,hi=sorted(tests.values(),key=lambda x:x["swap_p"])
lo["holm"]=min(1.,2*lo["swap_p"])
hi["holm"]=max(lo["holm"],hi["swap_p"])
out=dict(subjects=10,scans=100,test_events=y.size,classes=classes,
         input_digest=hashlib.sha256("".join(digests).encode()).hexdigest(),
         scores={k:summary(v) for k,v in acc.items()},tests=tests,
         temporal=contrast("sequence","map"))
Path("msc.json").write_text(json.dumps(out,indent=2,allow_nan=False))

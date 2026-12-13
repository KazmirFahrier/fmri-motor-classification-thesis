"""Four prespecified within scan spatial diagnostics on native motor maps."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

root=Path("/kaggle/input")
def one(name):
    path,=root.rglob(name)
    return path

pairs=json.loads(one("paired_events.json").read_text())
audit=pd.read_csv(one("private_audit.csv"))
bad=set(audit.loc[audit.unresolved,["subject_id","run_id","event_start"]].itertuples(index=False,name=None))
assert len(bad)==47
rows=[]
scans=[]
def unit(a):
    a=a-a.mean(-1,keepdims=True)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

def local_correlation(z,xyz,centers):
    # Pearson correlation in 6 mm spheres on the same physical lattice.
    balls=cKDTree(xyz).query_ball_point(centers,3.0001)
    counts=np.array([len(b) for b in balls])
    w=csr_matrix((np.ones(counts.sum()),np.concatenate(balls),np.r_[0,counts.cumsum()]),
                 shape=(len(balls),len(xyz)))
    m=w@z.T
    products=w@(z[:,None,:]*z[None,:,:]).reshape(16,-1).T
    cov=products.reshape(-1,4,4)-m[:,:,None]*m[:,None,:]/counts[:,None,None]
    sd=np.sqrt(np.maximum(np.diagonal(cov,axis1=1,axis2=2),1e-12))
    return cov/(sd[:,:,None]*sd[:,None,:])

def evaluate(z,xyz,world,centers):
    z=z.astype(float)
    cor=unit(z)@unit(z).T
    local=local_correlation(z,xyz,centers)
    # Centroid of positive excess above each map's 90th percentile.
    weights=np.maximum(z-np.maximum(0,np.percentile(z,90,axis=1))[:,None],0)
    assert (weights.sum(1)>0).all()
    centroid=weights@world/weights.sum(1)[:,None]
    dist=np.linalg.norm(centroid[:,None]-centroid[None,:],axis=2)
    # Independent halves of the mirrored schedule, not independent scans.
    contrasts=unit(z[:2]-z[2:])
    return cor,local,dist,float(contrasts[0]@contrasts[1])

keys=sorted({k for group in pairs.values() for k,a,b in group})
assert len(keys)==62
for key in keys:
    s=key.split("_")[0]
    r=int(key.split("-")[-1])
    with np.load(one(key+".npz")) as f:
        xyz,world,lab,maps,tr,shape=[f[k] for k in ("xyz","world","region","maps","tr","shape")]
        assert str(f["source"].item())==str(np.load(one(key+".aligned.npz"))["source"].item())
    roi=np.isin(lab,[7,17,26])
    coarse=roi&((xyz%2)==0).all(1)
    centers=xyz[coarse]
    # Use centers with at least ten samples even at 4 mm.
    centers=centers[cKDTree(centers).query_ball_point(centers,3.0001,return_length=True)>=10]
    assert len(centers)>30
    idx=tuple(xyz.T)
    vol=np.zeros(shape,dtype="f")
    vol[idx]=1
    denom=gaussian_filter(vol,1.25)[idx]
    smooth=[]
    for a in maps:
        vol[idx]=a
        smooth.append(gaussian_filter(vol,1.25)[idx]/denom)
    smooth=np.stack(smooth)
    for mode,data,keep in [("native",maps,roi),("smooth",smooth,roi),
                            ("coarse",maps,coarse),("both",smooth,coarse)]:
        cor,local,dist,sep=evaluate(data[:,keep],xyz[keep],world[keep],centers)
        scans.append(dict(subject=s,run=r,mode=mode,separation=sep,centers=len(centers)))
        for family,events in pairs.items():
            for scan,a,b in events:
                if key!=scan:
                    continue
                i,j=[int(np.flatnonzero(tr==event["tr"]).item()) for event in (a,b)]
                assert j==i^1 and a["label"]==b["label"]==2+i//2
                # Reference both classes from the other schedule half.
                other=j^2
                tag="control" if family=="controls" else ("target" if (s,r,a["tr"]) in bad else "other")
                advantage=local[:,i,j]-local[:,i,other]
                rows.append(dict(subject=s,run=r,arm=a["label"],group=tag,mode=mode,
                    pattern=cor[i,j]-cor[i,other],correct=float(cor[i,j]>cor[i,other]),
                    local=advantage.mean(),fraction=(advantage>0).mean(),
                    displacement=dist[i,j],center_margin=dist[i,other]-dist[i,j],
                    anchor=cor[j,i]-cor[j,i^2],separation=sep))
    print("processed",key,flush=True)

df=pd.DataFrame(rows)
sc=pd.DataFrame(scans)
assert df.groupby(["mode","group"]).size().to_list()==[36,41,26]*4
assert np.isfinite(df.select_dtypes("number")).all().all()
df.to_csv("private_fine.csv",index=False)
rng=np.random.default_rng(20261213)
ids=sorted(df.subject.unique())
w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=20000)
out={"lattice_range":[int(sc.centers.min()),int(sc.centers.max())]}
def interval(p,b):
    return [float(p),*np.percentile(b,[2.5,97.5]).tolist()]
def estimates(frame,metrics,name):
    out[name]={"people":frame.subject.nunique()}
    means={}
    for mode,h in frame.groupby("mode"):
        z=h.groupby("subject")[metrics].mean().reindex(ids)
        den=w@z.iloc[:,0].notna().astype(float).to_numpy()
        assert den.min()>0
        means[mode]=(z.mean().to_numpy(),w@z.fillna(0).to_numpy()/den[:,None])
        out[name][mode]={k:interval(v,b) for k,v,b in zip(metrics,means[mode][0],means[mode][1].T)}
        if "correct" in metrics:
            out[name][mode]["events_correct"]=int(h.correct.sum())
    for mode in ["smooth","coarse","both"]:
        p,b=[a-c for a,c in zip(means["native"],means[mode])]
        out[name]["native_minus_"+mode]={k:interval(v,t) for k,v,t in zip(metrics,p,b.T)}
    return means["native"]
metrics=["pattern","correct","local","fraction","displacement","center_margin","anchor"]
groups={tag:estimates(g,metrics,tag) for tag,g in df.groupby("group")}
estimates(sc,["separation"],"all_scans")
for tag in ["control","other"]:
    p,b=[a-c for a,c in zip(groups["target"],groups[tag])]
    out["target_minus_"+tag]={k:interval(v,t) for k,v,t in zip(metrics,p,b.T)}
Path("fine.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print("All four comparisons complete")

"""Offline diagnostic of repeated movements. No fitting or relabeling."""
import json
import hashlib
from pathlib import Path
import nibabel as nib
import pandas as pd
import numpy as np

def one(name):
    pattern = "*"+name[:-3]+"*" if name.endswith(".nii.gz") else name
    p, = [f for f in Path("/kaggle/input").rglob(pattern) if f.is_file()]
    return p

source=one("paired_events.json")
pairs=json.loads(source.read_text())
audit=pd.read_csv(one("private_audit.csv"))
assert len(audit)==139 and audit.unresolved.sum()==47
bad=set(audit.loc[audit.unresolved,["subject_id","run_id","event_start"]].itertuples(index=False,name=None))
atlas=nib.load(one("res-02_atlas-HOCPA_desc-th25_dseg.nii.gz"))
ref=nib.load(one("res-02_desc-brain_T1w.nii.gz"))
assert atlas.shape==ref.shape and np.allclose(atlas.affine,ref.affine)
grid=np.asarray(atlas.dataobj)[::2,::2,::2]
x=nib.affines.apply_affine(atlas.affine,2*np.indices(grid.shape).reshape(3,-1).T)[:,0]
labels=grid.ravel()
regions={side+name:(labels==code)&half for side,half in [("L_",x<0),("R_",x>0)]
         for code,name in [(7,"precentral"),(17,"postcentral"),(26,"SMA")]}
regions["visual"]=np.isin(labels,[22,23,24,32,36,47,48])
files={p.name.split(".")[0]:p for p in source.parent.glob("*.aligned.npz")}
assert len(files)==62
def corr(a,b):
    return np.corrcoef(a,b)[0,1]

rows=[]
dice=[]
for scan,path in sorted(files.items()):
    with np.load(path) as d:
        maps=d["maps"].astype(float)
        coverage=d["coverage"].astype(bool)
        dice.append(float(d["dice"]))
    assert maps.shape==(4,2,2,len(labels)) and np.isfinite(maps).all()
    subject=scan.split("_")[0]
    run=int(scan.split("-")[-1])
    for group,events in pairs.items():
        for key,a,b in events:
            if key!=scan:
                continue
            c=a["label"]
            assert a["tr"]+b["tr"]==224 and c==b["label"] and b["correct"]
            i,j=int(a["tr"]>112),int(b["tr"]>112)
            assert i!=j and i==1-a["first"]
            if group=="controls":
                assert a["correct"] and i==0
                tag="control"
            else:
                assert a["swapped"]
                tag="target" if (subject,run,a["tr"]) in bad else "other"
            for roi,mask in regions.items():
                keep=coverage&mask
                assert keep.sum()>10
                z=maps[...,keep].mean(2)
                left,right=z[c,i],z[c,j]
                opposite=z[c^1].mean(0)
                rows.append(dict(subject=subject,run=run,arm=c,group=tag,roi=roi,
                    coverage=keep.sum()/mask.sum(),a=left.mean(),b=right.mean(),
                    shift=left.mean()-right.mean(),absolute=abs(left.mean()-right.mean()),
                    distance=1-corr(left,right),
                    opposite=corr(left,opposite)-corr(right,opposite)))
frame=pd.DataFrame(rows)
assert np.isfinite(frame.select_dtypes("number")).all().all()
frame.to_csv("private_spatial.csv",index=False)
rng=np.random.default_rng(20261213)
ids=sorted(frame.subject.unique())
weights=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=20000)
out=dict(dice=[min(dice),max(dice)],pair_digest=hashlib.sha256(source.read_bytes()).hexdigest(),
         minimum_coverage=frame.groupby("roi").coverage.min().to_dict())
cols=["a","b","shift","absolute","distance","opposite"]
est={}
for tag,count in [("target",26),("other",41),("control",36)]:
    g=frame[frame.group==tag]
    assert len(g)==count*len(regions)
    table=g.groupby(["subject","roi"])[cols].mean().unstack().reindex(ids)
    assert table.dropna().shape[0]==g.subject.nunique()
    den=weights@table.iloc[:,0].notna().astype(float).to_numpy()
    assert den.min()>0
    est[tag]={}
    out[tag]=dict(n=count,people=g.subject.nunique())
    for col in cols:
        z=table[col][list(regions)]
        point=z.mean().to_numpy()
        boot=weights@z.fillna(0).to_numpy()/den[:,None]
        est[tag][col]=point,boot
        out[tag][col]=dict(zip(regions,point.tolist()))

def contrast(tag,col,baseline=None):
    p,b=est[tag][col]
    if baseline:
        q,d=est[baseline][col]
        p,b=p-q,b-d
    se=b.std(0)
    assert (se>0).all()
    radius=np.quantile(np.max(np.abs((b-p)/se),axis=1),.95)*se
    return {k:list(v) for k,v in zip(regions,zip(p,p-radius,p+radius))}
out["paired"]={k:contrast("target",k) for k in ["shift","opposite"]}
for base in ["other","control"]:
    out["versus_"+base]={k:contrast("target",k,base) for k in ["absolute","distance","opposite"]}
Path("regions.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print("Verified 62 maps and 103 pairs")

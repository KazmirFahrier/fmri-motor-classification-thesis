"""Frozen prediction branch and separate matched map diagnostics."""
import requests,gzip,hashlib
import nibabel as nib
from requests.adapters import HTTPAdapter
from scipy.ndimage import map_coordinates
adjusted=np.full(shape,-1)

def one(pattern):
    path,=Path("/kaggle/input").rglob(pattern)
    return path

reg=json.loads(one("regional.json").read_text())["registration"]
name="res-02_atlas-HOCPA_desc-th25_dseg.nii.gz"
url="https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_"+name
response=requests.get(url,timeout=90)
response.raise_for_status()
assert hashlib.sha256(response.content).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
atlas=nib.Nifti1Image.from_bytes(gzip.decompress(response.content))
labels=np.asarray(atlas.dataobj)
# INSERT
                # Add a fixed quarter of the personal centroid contrast.
                # Scale by calibration prototype distance; do not use test labels.
                direction=personal[2]-personal[3]
                midpoint=(personal[2]+personal[3])/2
                distance=direction@direction
                assert distance>0
                extra=2*((v[test]-midpoint)@direction)/distance
                updated=score[test]+.25*extra
                adjusted[fold_index//6,va[test]]=np.where(
                    base[test]>=2,np.where(updated>=0,2,3),base[test])
# INSERT
assert np.isin(adjusted,np.arange(4)).all() and ok.sum()==13231
assert np.array_equal(pred[pred<2],adjusted[pred<2])
report["adjustment"]={}
def estimate(values):
    val=np.isfinite(values)
    w=weights[:,val]
    w=w[w.sum(1)>0]
    return dict(n=int(val.sum()),mean=float(values[val].mean()),
                ci=np.quantile((w@values[val])/w.sum(1),[.025,.975]).tolist())

with threadpool_limits(limits=2):
    for name,mask in dict(overall=y>=0,arms=y>=2,forearm=y==2,upper=y==3,last=runs==6).items():
        hit=adjusted==y
        def participant(a):
            return a[:,mask].reshape(5,62,-1).mean((0,2))
        assert np.unique(np.unique(people[mask],return_counts=True)[1]).size==1
        report["adjustment"][name]=dict(original=estimate(participant(ok)),
            adjusted=estimate(participant(hit)),delta=estimate(participant(hit)-participant(ok)),
            fixed=int((mask&hit&~ok).sum()),lost=int((mask&ok&~hit).sum()))
save("contrast complete")
# Use the same 32 grid and fixed smoothing for all seeds and participants.
subjects=np.unique(people)
left=idx[:,:4]
left=np.take_along_axis(left,np.argsort(y[left],axis=1),axis=1)
mirror=np.empty(len(y),int)
mirror[idx]=idx[:,::-1]
left=left.reshape(62,6,4).transpose(0,2,1)[:,2:]
right=mirror[left]
both=(~ok[:,left])&(~ok[:,right])
clean=ok[:,left]&ok[:,right]
assert both.sum()==149 and np.array_equal(y[left],y[right])
names=["L_pre","L_post","L_SMA","R_pre","R_post","R_SMA","global"]
metrics=np.full((62,2,6,len(names),4),np.nan)
sizes=[]
paths=_gather(SOURCE_FAMILIES[1]["inputs"],"ns32")
assert len(paths)==62

def unit(x):
    x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

for person,sub in enumerate(subjects):
    roi=masks(sub)
    sizes.append([int(m.sum()) for m in roi])
    assert min(sizes[-1])>=2
    path,=[p for p in paths if p.name==sub+".npz"]
    with np.load(path) as f:
        rec=json.loads(str(f["records_json"]))
        ids=np.flatnonzero(people==sub)
        assert [records[j] for j in ids]==rec
        block=preprocess_sequence(f["sigma1p4_offset_3_length_8_sequence"].astype("f"),rec).mean(1)
    arm=block[np.searchsorted(ids,np.stack([left[person],right[person]],axis=-1))]
    for k,mask in enumerate(roi+[slice(None)]):
        x=arm[...,mask].astype(float)
        avg=x.mean(2)
        templates=unit((avg.sum(1,keepdims=True)-avg)/5)
        support=(unit(x)*templates[:,:,None,:]).sum(-1)
        rival=(unit(x)*templates[::-1,:,None,:]).sum(-1)
        # Compare paired similarity with mean intended vs rival template evidence.
        similarity=(unit(x[:,:,0])*unit(x[:,:,1])).sum(-1)
        metrics[person,:,:,k,:]=np.stack([support.mean(2),rival.mean(2),
            (support-rival).mean(2),similarity],axis=-1)
    if person%10==9:
        print("verified maps",person+1,flush=True)
assert np.isfinite(metrics).all()
report["min_voxels"]=np.min(sizes,0).tolist()
report["regions"]={}
with threadpool_limits(limits=2):
    for k,name in enumerate(names):
        def reduce(mask):
            n=mask.sum((0,3))[:,:,None]
            sums=(mask[...,None]*metrics[None,:,:,:,k,:]).sum((0,3))
            return np.divide(sums,n,out=np.full_like(sums,np.nan),where=n>0)
        error,correct=reduce(both),reduce(clean)
        valid=np.isfinite(error[:,:,0]+correct[:,:,0])
        assert valid.any(1).sum()==21
        report["regions"][name]={}
        for j,key in enumerate(["intended","other","separation","similarity"]):
            def avg(z):
                a=np.where(valid,z[:,:,j],0).sum(1)
                return np.divide(a,valid.sum(1),out=np.full(62,np.nan),where=valid.any(1))
            e,c=avg(error),avg(correct)
            report["regions"][name][key]=dict(error=estimate(e),correct=estimate(c),delta=estimate(e-c))
save("complete")
(work/"geometry.json").write_text(json.dumps(report,indent=2,allow_nan=False))

"""Extract sparse native motor maps on Kaggle; never retain raw scans."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import nibabel as nib
import numpy as np
import requests
from scipy.ndimage import map_coordinates, binary_dilation, gaussian_filter
from scipy.spatial.transform import Rotation
from nibabel.affines import apply_affine

root=Path("/kaggle/input")
atlas_file,=[p for p in root.rglob("*HOCPA_desc-th25_dseg.nii*") if p.is_file()]
atlas=nib.load(atlas_file)
labels=np.asarray(atlas.dataobj)
flip=np.diag([-1.,-1.,1.,1.])
motions=sorted(root.rglob("sub-*.motion.json"))
assert len(motions)==62
out=Path("native")
out.mkdir(exist_ok=True)

def extract(path):
    key=path.name.split(".")[0]
    meta=json.loads(path.read_text())
    cache,=root.rglob(key+".aligned.npz")
    with np.load(cache) as old:
        assert str(old["source"].item())==meta["sha256"]
        tx,center=old["tx"],old["center"]
    url="https://s3.amazonaws.com/openneuro.org/ds004044/"+key.split("_")[0]+"/ses-1/func/"+key+"_bold.nii.gz"
    temp=Path("/tmp")/(key+".nii.gz")
    for attempt in range(4):
        try:
            digest=hashlib.sha256()
            with requests.get(url,stream=True,timeout=120) as response,temp.open("wb") as f:
                response.raise_for_status()
                for piece in response.iter_content(1024*1024):
                    digest.update(piece)
                    f.write(piece)
            assert digest.hexdigest()==meta["sha256"]
            break
        except Exception:
            if attempt==3:
                raise
            time.sleep(3)
    img=nib.load(temp)
    data=np.asanyarray(img.dataobj)
    temp.unlink()
    assert data.shape[-1]==232 and np.allclose(img.header.get_zooms()[:3],2)
    shape=data.shape[:3]
    # Atlas to subject transform was stored in physical LPS coordinates.
    T=np.eye(4)
    T[:3,:3]=tx[:9].reshape(3,3)
    T[:3,3]=center+tx[9:]-T[:3,:3]@center
    inv=np.linalg.inv(flip@atlas.affine)@np.linalg.inv(T)@flip@img.affine
    ijk=np.indices(shape,dtype=np.int16).reshape(3,-1).T
    coords=apply_affine(inv,ijk)
    lab=map_coordinates(labels,coords.T,order=0).reshape(shape)
    roi=np.isin(lab,[7,17,26])
    # Keep a margin for normalized smoothing around the motor mask.
    ref=data[...,112].astype("f")
    brain=gaussian_filter(ref,1)>.18*np.percentile(ref,99)
    mask=binary_dilation(roi,iterations=7)&brain
    xyz=np.argwhere(mask)
    motion=np.array(meta["parameters"])
    ctr=(np.array(shape)-1)/2
    a=np.empty((232,len(xyz)),dtype="f")
    for i,p in enumerate(motion):
        loc=(xyz-ctr)@Rotation.from_rotvec(p[3:]).as_matrix().T+ctr+p[:3]/2
        a[i]=map_coordinates(data[...,i],loc.T,order=1,output=np.float32)
    design=np.column_stack([np.ones(232),np.linspace(-1,1,232),motion])
    a-=design@np.linalg.lstsq(design,a,rcond=None)[0]
    a/=np.maximum(a.std(0),1.)
    events=meta["events"]
    assert [e["label"] for e in events]==[2,2,3,3]
    tr=np.array([e["tr"] for e in events])
    assert np.all(tr.reshape(2,2).sum(1)==224)
    maps=np.stack([a[t+3:t+11].mean(0) for t in tr])
    world=apply_affine(atlas.affine,apply_affine(inv,xyz))
    assert np.isfinite(maps).all() and (roi&mask).sum()>1000
    np.savez_compressed(out/(key+".npz"),xyz=xyz.astype("i2"),shape=shape,
        region=lab[mask],world=world.astype("f"),tr=tr,maps=maps,source=meta["sha256"])
    print("verified",key,flush=True)

with ThreadPoolExecutor(4) as pool:
    list(pool.map(extract,motions))
assert len(list(out.glob("*.npz")))==62

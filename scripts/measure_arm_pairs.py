"""Raw image audit. Run with one BLAS thread per worker."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates, gaussian_filter, binary_erosion, affine_transform
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor

def fit(ref):
    # Fixed reference gradient, rotation around the image center, isotropic 2 mm.
    center = (np.array(ref.shape)-1)/2
    ref = gaussian_filter(ref,.85)
    mask = ref > .20*np.percentile(ref,99)
    xyz = np.argwhere(mask)[::20].T.astype(float)
    pos = xyz-center[:,None]
    target = ref[tuple(xyz.astype(int))]
    g = np.array([a[tuple(xyz.astype(int))] for a in np.gradient(ref)])
    jac = np.column_stack([g.T,np.cross(pos.T,g.T),target,np.ones(len(target))])
    inv = np.linalg.pinv(jac)[:6]
    def estimate(frame):
        frame = gaussian_filter(frame,.85)
        p = np.zeros(6)
        for _ in range(12):
            coords = Rotation.from_rotvec(p[3:]).as_matrix()@pos+(center+p[:3])[:,None]
            residual = target-map_coordinates(frame,coords,order=1)
            step = inv@residual
            p += step
            if np.linalg.norm(step[:3])+30*np.linalg.norm(step[3:])<.002:
                break
        return np.r_[p[:3]*2,p[3:]]
    return estimate

def check(ref,estimate):
    p = np.array([1.2,-.6,.8,.008,-.006,.012])
    c = (np.array(ref.shape)-1)/2
    rot = Rotation.from_rotvec(-p[3:]).as_matrix()
    shifted = affine_transform(ref,rot,c-rot@(c+p[:3]/2),order=3)
    return (estimate(shifted)-p).tolist()

def measure(job):
    root,key,events = job
    dst = root/(key+'.motion.json')
    if dst.exists():
        return
    src = root/(key+'_bold.nii.gz')
    image = nib.load(src)
    if image.shape!=(100,100,72,232) or not np.allclose(image.header.get_zooms(),2,rtol=0,atol=1e-5):
        raise ValueError((key,image.shape,image.header.get_zooms()))
    x = np.asanyarray(image.dataobj)
    ref = x[...,112].astype('f')
    estimate = fit(ref)
    err = check(ref,estimate)
    motion = np.array([estimate(x[...,i].astype('f')) for i in range(232)])
    fd = np.r_[0,abs(np.diff(motion,axis=0))@np.array([1,1,1,50,50,50])]
    # Fixed tissue proxy. Sample every eighth retained voxel in reference space.
    mask = binary_erosion(ref>.4*np.percentile(ref,99),iterations=2)
    xyz = np.argwhere(mask)[::8].T.astype(float)
    center = ((np.array(ref.shape)-1)/2)[:,None]
    raw = x[tuple(xyz.astype(int))].T.astype('f')
    dv = np.r_[0,np.sqrt(np.mean(np.diff(raw,axis=0)**2,axis=1))]*100/np.median(raw)
    aligned = []
    for i,p in enumerate(motion):
        coords = Rotation.from_rotvec(p[3:]).as_matrix()@(xyz-center)+center+p[:3,None]/2
        aligned.append(map_coordinates(x[...,i],coords,order=1,output=np.float32))
    a = np.array(aligned,dtype=float)
    design = np.column_stack([np.ones(len(a)), np.linspace(-1,1,len(a)),motion])
    a -= design@np.linalg.lstsq(design,a,rcond=None)[0]
    a /= np.maximum(a.std(0),1.)
    maps = []
    for e in events:
        t = e['tr']
        w = slice(t+3,t+11)
        m = a[w].mean(0)
        maps.append(m)
        e.update(fd=fd[t:t+8].mean(), peak_fd=fd[t:t+8].max(), delayed_fd=fd[w].mean(),
                 dvars=float(dv[w].mean()), strength=np.sqrt(np.mean(m*m)),
                 coherence=np.corrcoef(a[t+3:t+7].mean(0),a[t+7:t+11].mean(0))[0,1])
    corr = np.corrcoef(maps)
    for i,e in enumerate(events):
        e.update(mirror=corr[i,i^1],opposite=corr[i,[i^2,i^3]].mean())
    result = dict(events=events,synthetic_error=err,parameters=motion.tolist(),fd=fd.tolist(),
                  dvars=dv.tolist(),sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    tmp = dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.rename(dst)
    print(key, np.round(err,4),np.round(np.percentile(fd,[50,99]),3),flush=True)

if __name__=='__main__':
    root = Path(sys.argv[1])
    runs = json.loads((root/'runs.json').read_text())
    import time
    with ProcessPoolExecutor(2) as pool:
        for _ in range(360):
            pending = [k for k in runs if not (root/(k+'.motion.json')).exists()]
            if not pending:
                break
            ready = [(root,k,runs[k]) for k in pending if (root/(k+'_bold.nii.gz')).exists()]
            if ready:
                list(pool.map(measure,ready))
            else:
                time.sleep(10)
        else:
            raise RuntimeError(pending)

"""Motion corrected event halves in common anatomical space for diagnostic use."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import csv
import json
import sys
import numpy as np
import SimpleITK as sitk
import nibabel as nib
from scipy.ndimage import map_coordinates, binary_opening, binary_fill_holes, label, gaussian_filter
from scipy.spatial.transform import Rotation

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)

def register(fixed, moving):
    initial = sitk.CenteredTransformInitializer(fixed,moving,sitk.AffineTransform(3),
                                               sitk.CenteredTransformInitializerFilter.MOMENTS)
    reg = sitk.ImageRegistrationMethod()
    reg.SetInitialTransform(initial,inPlace=True)
    reg.SetMetricAsMattesMutualInformation(40)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(.2,20261212)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel([3,2,1])
    reg.SetSmoothingSigmasPerLevel([2,1,0])
    reg.SetOptimizerAsRegularStepGradientDescent(1.,.005,100)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.Execute(fixed,moving)
    return initial

def project(job):
    root, schedules, key, digest = job
    dest = root/(key+'.aligned.npz')
    if dest.exists():
        return
    meta = json.loads((root/(key+'.motion.json')).read_text())
    path = root/(key+'_bold.nii.gz')
    if not digest == meta['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(key)
    image = nib.load(path)
    x = np.asanyarray(image.dataobj)
    ref = x[...,112].astype('f')
    blobs,_ = label(binary_opening(gaussian_filter(ref,1)>.18*np.percentile(ref,99),iterations=2))
    mask = binary_fill_holes(blobs==1+np.bincount(blobs.ravel())[1:].argmax())
    fixed = sitk.ReadImage(str(root/'res-02_desc-brain_T1w.nii.gz'),sitk.sitkFloat32)
    moving = sitk.GetImageFromArray((ref*mask).T.copy())
    affine = np.diag([-1.,-1.,1.,1.])@image.affine
    moving.SetSpacing((2.,2.,2.))
    moving.SetOrigin(affine[:3,3])
    moving.SetDirection((affine[:3,:3]/2).ravel())
    tx = register(fixed,moving)
    def warp(arr):
        im = sitk.GetImageFromArray(arr.T.copy())
        im.CopyInformation(moving)
        return sitk.GetArrayFromImage(sitk.Resample(im,fixed,tx,sitk.sitkLinear,0.,sitk.sitkFloat32)).T
    brain = sitk.GetArrayFromImage(fixed).T>0
    coverage = warp(mask.astype('f'))>.5
    dice = 2*(brain&coverage).sum()/(brain.sum()+coverage.sum())
    rows = list(csv.DictReader((schedules/(key+'_events.tsv')).read_text().splitlines(),delimiter='\t'))
    names = ['Left leg movements','Right leg movements','Forearm movements','Upper arm movements']
    times = np.array([[int(float(r['onset'])/2) for r in rows if r['trial_type']==n] for n in names])
    if times.shape!=(4,2) or not np.all(times.sum(1)==224) or list(times[2:].flat)!=[e['tr'] for e in meta['events']]:
        raise ValueError(key)
    motion = np.asarray(meta['parameters'])
    # Sample the same two halves as the prior audit, at 4 mm spacing.
    coarse = mask[::2,::2,::2]
    xyz = 2*np.argwhere(coarse).T
    center = ((np.array(ref.shape)-1)/2)[:,None]
    a = np.empty((232,xyz.shape[1]))
    for i,p in enumerate(motion):
        coords = Rotation.from_rotvec(p[3:]).as_matrix()@(xyz-center)+center+p[:3,None]/2
        a[i] = map_coordinates(x[...,i],coords,order=1,output=np.float32)
    design = np.column_stack([np.ones(len(a)),np.linspace(-1,1,len(a)),motion])
    a -= design@np.linalg.lstsq(design,a,rcond=None)[0]
    a /= np.maximum(a.std(0),1.)
    maps = []
    weight = np.zeros_like(ref)
    weight[::2,::2,::2] = coarse
    weight = np.maximum(gaussian_filter(weight,1.25),.03)
    for t in times.flat:
        for offset in [3,7]:
            vol = np.zeros_like(ref)
            vol[tuple(xyz)] = a[t+offset:t+offset+4].mean(0)
            maps.append(warp(gaussian_filter(vol,1.25)/weight)[::2,::2,::2])
    np.savez_compressed(dest,maps=np.array(maps).reshape(4,2,2,-1),
                        coverage=coverage[::2,::2,::2].ravel(),dice=dice,tx=tx.GetParameters(),
                        center=tx.GetCenter(),source=digest)
    print(key,round(dice,3),flush=True)

if __name__=='__main__':
    root = Path(sys.argv[1])
    hashes = json.loads((root/'audit.json').read_text())['sha256']
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(project,[(root,Path(sys.argv[2]),k,h) for k,h in hashes.items()]))

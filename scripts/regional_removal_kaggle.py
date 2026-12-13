"""Kaggle only. The builder prepends the frozen protocol and registration function."""
import subprocess
import sys
import io
import gzip
import requests
from sklearn.svm import SVC
from scipy.ndimage import map_coordinates, gaussian_filter
from threadpoolctl import threadpool_limits

work = Path('/kaggle/working')
require(work.is_dir() and Path('/kaggle/input').is_dir(), 'Requires Kaggle')
try:
    import SimpleITK as sitk
    import nibabel as nib
except ImportError:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','SimpleITK==2.5.3','nibabel'])
    import SimpleITK as sitk
    import nibabel as nib
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
session = requests.Session()
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
session.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=[429,500,502,503,504])))

def checkpoint(stage):
    report['stage'] = stage
    tmp = work/'regional.tmp'
    tmp.write_text(json.dumps(report,allow_nan=False))
    tmp.replace(work/'regional.json')
    print(stage,flush=True)

def reference(name,digest):
    path = Path('/tmp')/name
    url = 'https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_'+name
    r = session.get(url,timeout=90)
    r.raise_for_status()
    require(hashlib.sha256(r.content).hexdigest()==digest,'Template changed')
    path.write_bytes(r.content)
    return sitk.ReadImage(str(path),sitk.sitkFloat32)

def volume(subject,denoised):
    stem = f'{subject}_ses-1_task-motor_run-1_space-T1w_desc-preproc_bold'
    url = f'https://s3.amazonaws.com/openneuro.org/ds004044/derivatives/fmriprep/{subject}/'+stem
    url += '_denoised.nii.gz' if denoised else '.nii.gz'
    end = 65535 if denoised else 8388607
    with session.get(url,headers={'Range':f'bytes=0-{end}'},stream=True,timeout=120) as r:
        r.raise_for_status()
        with gzip.GzipFile(fileobj=r.raw) as f:
            h = nib.Nifti1Header.from_fileobj(f)
            if denoised:
                return h
            f.seek(int(h['vox_offset']))
            shape = h.get_data_shape()[:3]
            dtype = h.get_data_dtype()
            raw = np.frombuffer(f.read(int(np.prod(shape))*dtype.itemsize),dtype=dtype).reshape(shape,order='F')
            slope,offset = h.get_slope_inter()
            x = raw.astype(float) if slope is None else raw.astype(float)*slope+offset
            print(subject, 'NIfTI scaling',slope,offset,'intensity',np.percentile(x,[1,50,99]),flush=True)
            return h,x.astype('f')

def regions(subject):
    h,x = volume(subject,False)
    den = volume(subject,True)
    require(h.get_data_shape()[:3]==den.get_data_shape()[:3] and
            np.allclose(h.get_best_affine(),den.get_best_affine(),atol=.001),'Geometry mismatch '+subject)
    affine = np.diag([-1.,-1.,1.,1.])@h.get_best_affine()
    spacing = np.linalg.norm(affine[:3,:3],axis=0)
    mask = x>.15*np.percentile(x,99)
    moving = sitk.GetImageFromArray((x*mask).T.copy())
    moving.SetSpacing(spacing)
    moving.SetOrigin(affine[:3,3])
    moving.SetDirection((affine[:3,:3]/spacing).ravel())
    tx = register(fixed,moving)
    det = np.linalg.det(np.array(tx.GetMatrix()).reshape(3,3))
    warped = sitk.Resample(moving,fixed,tx,sitk.sitkLinear,0.,sitk.sitkFloat32)
    brain = sitk.GetArrayFromImage(fixed)>0
    overlap = sitk.GetArrayFromImage(warped)>0
    dice = float(2*(brain&overlap).sum()/(brain.sum()+overlap.sum()))
    require(det>0 and dice>=.70,f'Alignment failed {subject}: {dice} {det}')
    roi = sitk.GetArrayFromImage(sitk.Resample(atlas,moving,tx.GetInverse(),sitk.sitkNearestNeighbor,0.,sitk.sitkUInt8)).T
    report['registration'][subject] = dict(dice=dice,det=det,transform=tx.GetParameters(),center=tx.GetCenter())
    for grid in [24,32]:
        coords = np.meshgrid(*[np.linspace(0,d-1,grid) for d in roi.shape],indexing='ij')
        labels = map_coordinates(roi,coords,order=0)
        rng = np.random.default_rng(20261212+grid*100+int(subject[-2:]))
        masks = {}
        for name,ids in [('sensor',[7,17,26]),('visual',[22,23,24,32,36,47,48])]:
            selected = np.flatnonzero(np.isin(labels,ids))
            pool = np.flatnonzero((labels.ravel()>0)&~np.isin(labels.ravel(),ids))
            require(20<len(selected)<len(pool),'Mask size failure')
            masks[name] = selected
            for j in range(10):
                field = gaussian_filter(rng.normal(size=labels.shape),grid/12).ravel()
                masks[f'{name}_control{j}'] = pool[np.argsort(field[pool])[-len(selected):]]
        report['registration'][subject][str(grid)] = {k:len(v) for k,v in masks.items()}
        all_masks[grid,subject] = masks

def evaluate_fold(fold):
    idx = len(report['folds'])
    split = splits[idx]
    train,val = split['train_idx'],split['val_idx']
    check_split(records,train,val)
    require(split['split']==fold['split'] and train.tolist()==fold['train_idx'] and
            val.tolist()==fold['val_idx'],'Split mismatch')
    name = fold['selected_candidate']
    grid,block = blocks[name]
    mean,scale = standardize(block,train)
    xt = ((block[train]-mean)/scale).astype(float)
    xv = ((block[val]-mean)/scale).astype(float)
    model = SVC(C=1e-4,kernel='precomputed',decision_function_shape='ovr',random_state=0)
    model.fit(xt@xt.T,y[train])
    kernel = xv@xt.T
    scores = model.decision_function(kernel)
    require(np.allclose(scores,fold['decision_scores'],atol=1e-5,rtol=0) and
            scores.argmax(1).tolist()==fold['independent'] and
            apply_balanced_assignment(scores,val,records).tolist()==fold['balanced'],'Frozen replay mismatch')
    subjects = np.array([records[i]['subject_id'] for i in val])
    groups = {s:np.flatnonzero(subjects==s) for s in np.unique(subjects)}
    out = dict(split=split['split'],candidate=name,idx=val.tolist(),baseline=fold['independent'],predictions={})
    for rule in all_masks[grid,subjects[0]]:
        # Setting standardized features to zero subtracts only their contribution.
        masked = kernel.copy()
        for s,rows in groups.items():
            cols = all_masks[grid,s][rule]
            masked[rows] -= xv[np.ix_(rows,cols)]@xt[:,cols].T
        if idx==0 and rule in ('sensor','visual'):
            direct = xv.copy()
            for s,rows in groups.items():
                direct[np.ix_(rows,all_masks[grid,s][rule])] = 0
            require(np.allclose(masked,direct@xt.T,atol=1e-6),'Removal check failed')
        out['predictions'][rule] = model.decision_function(masked).argmax(1).tolist()
    report['folds'].append(out)
    checkpoint(f'validated fold {idx+1}/30')

report = dict(registration={},folds=[])
all_masks = {}
source = list(Path('/kaggle/input').rglob('prediction_recovery.json'))
require(len(source)==1,'Missing prediction archive')
archive = json.loads(source[0].read_text())
records = archive['records']
require(record_digest(records)=='dcd2b3e38162626aff399cda855b409ed9acb5d1bc052744501e7a94afca9289'
        and len(archive['folds'])==30,'Unexpected archive')
splits = outer_splits(records)
y = np.array([r['class_id'] for r in records])
fixed = reference('res-02_desc-brain_T1w.nii.gz','d61f82b5b17ff0fffb19ddc1566da398cbc7dd335d97e7410f09e9caa0f7b0af')
atlas = reference('res-02_atlas-HOCPA_desc-th25_dseg.nii.gz','b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41')
regions('sub-02')
checkpoint('first alignment verified')
blocks = {}
for family in SOURCE_FAMILIES[:2]:
    grid = family['grid']
    for sigma,key in family['entries']:
        name = candidate_name(grid,sigma)
        if name in {f['selected_candidate'] for f in archive['folds']}:
            block,labels,recs = load_and_preprocess(family['inputs'],key,grid**3,family['path_filter'])
            require(recs==records and np.array_equal(y,labels),'Rows changed')
            blocks[name] = (grid,block)
checkpoint('features verified')
with threadpool_limits(limits=3):
    for fold in archive['folds']:
        for s in sorted({records[j]['subject_id'] for j in fold['val_idx']}):
            if s not in report['registration']:
                regions(s)
                checkpoint('registered '+s)
        evaluate_fold(fold)
require(len(report['registration'])==62,'Missing subjects')
baseline = np.full((5,len(y)),-1)
pred = {k:baseline.copy() for k in report['folds'][0]['predictions']}
for i,f in enumerate(report['folds']):
    baseline[i//6,f['idx']] = f['baseline']
    for k,p in pred.items():
        p[i//6,f['idx']] = f['predictions'][k]
require((baseline>=0).all() and all((p>=0).all() for p in pred.values()),'Incomplete predictions')
lookup = {(r['subject_id'],r['run_id'],r['event_start']):i for i,r in enumerate(records)}
arm = y>=2
wrong = arm & (baseline==(y^1)).all(0)
mirror = np.array([lookup[s,r,224-t] for s,r,t in lookup])
paired = wrong & (baseline==y).all(0)[mirror]
require(wrong.sum()==139 and paired.sum()==67,'Matched subset changed')
people = np.array([r['subject_id'] for r in records])
draws = np.random.default_rng(20261212).integers(62,size=(20000,62))
summary = {}
for region in ['sensor','visual']:
    p = pred[region]
    controls = np.stack([pred[f'{region}_control{j}'] for j in range(10)])
    diff = (p==y).astype(float)-(controls==y).mean(0)
    def estimate(mask):
        d = np.array([diff[:,mask&(people==s)].mean() for s in np.unique(people)])
        return [float(d.mean()),*np.quantile(d[draws].mean(1),[.025,.975]).tolist()]
    summary[region] = dict(arm_accuracy=float((p[:,arm]==y[arm]).mean()),
        original=float((baseline[:,arm]==y[arm]).mean()),
        control=float((controls[:,:,arm]==y[arm]).mean()),
        arm_minus_control=estimate(arm),leg_minus_control=estimate(~arm),
        arm_rescued=int(((baseline!=y)&(p==y)&arm).sum()),
        arm_lost=int(((baseline==y)&(p!=y)&arm).sum()),
        paired_rescued=int((p[:,paired]==y[paired]).sum()),
        mirror_lost=int((p[:,mirror[paired]]!=y[mirror[paired]]).sum()))
report['summary'] = summary
print(summary,flush=True)
checkpoint('complete')

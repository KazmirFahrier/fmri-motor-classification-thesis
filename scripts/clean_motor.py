"""Private Kaggle controls. Helpers are inserted by stage_clean_motor.py."""
import base64
from itertools import combinations
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import distance_transform_edt
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

root = Path("/kaggle/input")
work = Path("/kaggle/working")
assert root.is_dir() and work.is_dir()
archive = json.loads(next(root.rglob("prediction_recovery.json")).read_text())
registration = json.loads(next(root.rglob("regional.json")).read_text())["registration"]
assert record_digest(archive["records"]) == "dcd2b3e38162626aff399cda855b409ed9acb5d1bc052744501e7a94afca9289"
records = corrected_records(archive["records"])
people = np.array([r["subject_id"] for r in records])
runs = np.array([r["run_id"] for r in records])
y = np.array([r["class_id"] for r in records])
subjects = sorted(set(people))
assert len(subjects)==62 and len(y)==2976
assert np.array_equal(y.reshape(-1,8), y.reshape(-1,8)[:,::-1])
assert np.all(np.sort(y.reshape(-1,8),axis=1)==np.repeat(np.arange(4),2))
splits = outer_splits(records)
assert len(splits)==len(archive["folds"])==30
choices = {}
for i,(sp,f) in enumerate(zip(splits,archive["folds"])):
    for key in ("train_idx","val_idx"):
        assert sp[key].tolist()==f[key]
    check_split(records,sp["train_idx"],sp["val_idx"])
    choices.setdefault(f["selected_candidate"],[]).append(i)
assert set(choices)=={"grid24_sigma1.1","grid24_sigma1.4","grid32_sigma1.4","grid32_sigma1.8"}
budgets = {5:1}
report = dict(folds=[])
with TemporaryDirectory() as tmp:
    path = Path(tmp)/"ref.nii.gz"
    path.write_bytes(base64.b64decode(TEMPLATE))
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="d61f82b5b17ff0fffb19ddc1566da398cbc7dd335d97e7410f09e9caa0f7b0af"
    ref = nib.load(str(path))
    brain = (np.asarray(ref.dataobj)>0).astype("u1")


def tissue(sub, image):
    cfg = registration[sub]
    assert cfg["dice"]>=.70
    tx,c = np.array(cfg["transform"]),np.array(cfg["center"])
    a = np.linalg.inv(tx[:9].reshape(3,3))
    transform = np.eye(4)
    transform[:3,:3] = a
    transform[:3,3] = c-a@(c+tx[9:])
    flip = np.diag([-1.,-1.,1.,1.])
    grid = np.linalg.inv(ref.affine)@flip@transform@flip@image.affine
    mask = affine_transform(brain,grid,output_shape=image.shape[:3],order=0)>0
    spacing = image.header.get_zooms()[:3]
    dist = distance_transform_edt(mask,sampling=spacing)-distance_transform_edt(~mask,sampling=spacing)
    assert .05 < mask.mean() < .85
    return dict(strict=dist>2, core=dist>6, edge=abs(dist)<=6, far=dist< -6)


def trace(sub,r,temp):
    path = temp/"raw.nii.gz"
    assert fetch(f"{BUCKET}/{sub}/ses-1/func/{sub}_ses-1_task-motor_run-{r:02d}_bold.nii.gz",path)
    image = nib.load(str(path))
    assert image.shape==(100,100,72,232) and np.allclose(image.header.get_zooms(),2,atol=1e-5)
    x = np.asanyarray(image.dataobj)
    baseline = x[...,112].astype("f")
    estimator = fit(baseline)
    err = np.abs(check(baseline,estimator))
    p = np.array([estimator(x[...,i].astype("f")) for i in range(232)])
    assert np.isfinite(p).all() and np.isfinite(err).all()
    path.unlink()
    dp = np.diff(p,axis=0,prepend=p[:1])
    fd = abs(dp)@np.array([1,1,1,50,50,50])
    z = np.column_stack([p-p.mean(0),dp])
    z = np.column_stack([z,z*z])
    z -= z.mean(0)
    return z,fd,[err[:3].max(),err[3:].max()]


def sample(data, mask, sigma, grids, cache):
    # Normalized convolution never imports excluded intensities. Resample
    # numerator and support together, then normalize on retained grid points.
    key = (id(mask),sigma)
    if key not in cache:
        weight = gaussian_filter(mask.astype("f"),sigma)
        cache[key] = {}
        for g in grids:
            den = resize(weight,(g,)*3)
            keep = zoom(mask.astype("u1"),g/np.array(mask.shape),order=0)>0
            keep &= den>.05
            assert keep.any()
            cache[key][g] = keep,den[keep]
    numerator = gaussian_filter(np.where(mask,data,0.),sigma)
    assert np.isfinite(numerator).all()
    out = {}
    for g in grids:
        dims = (g,)*3
        keep,den = cache[key][g]
        v = resize(numerator,dims)[keep]/den
        row = np.zeros(dims,"f")
        row[keep] = zscore(v)
        out[g] = row.ravel()
    return out


def scan(sub,r,rows,temp):
    z,fd,err = trace(sub,r,temp)
    path = temp/"den.nii.gz"
    stem = f"{sub}_ses-1_task-motor_run-{r}_space-T1w_desc-preproc_bold_denoised.nii.gz"
    assert fetch(f"{BUCKET}/derivatives/fmriprep/{sub}/{stem}",path)
    image = nib.load(str(path))
    assert image.shape[3]==232 and len(rows)==8
    masks = tissue(sub,image)
    x = np.asarray(image.dataobj,dtype="f")
    path.unlink()
    start = np.array([e["event_start"] for e in rows],int)
    times = start[:,None]+3+np.arange(8)
    assert times.min()>=0 and times.max()<232
    nuisance = np.column_stack([z,fd])
    outputs = {"motion":nuisance[start[:,None]+np.arange(11)].reshape(8,-1)}
    # Regress only on voxels used by the strict branch, without labels.
    strict = masks["strict"]
    signal = x[strict].T
    coeff = np.linalg.pinv(z).astype("f")@signal
    clean = signal[times.ravel()]-z[times.ravel()].astype("f")@coeff
    residual = np.zeros(strict.shape,"f")
    cache = {}
    for slot,t in enumerate(times.ravel()):
        volume = x[...,t]
        residual[strict] = clean[slot]
        for sigma,grids in [(1.1,[24]),(1.4,[24,32]),(1.8,[32])]:
            smooth = gaussian_filter(volume,sigma)
            mid = zscore(resize(smooth,EXTRACTION_SHAPE))
            branches = {"reference":{g:zscore(resize(mid,(g,)*3)).ravel() for g in grids},
                        "direct":{g:zscore(resize(smooth,(g,)*3)).ravel() for g in grids},
                        "masked":sample(volume,strict,sigma,grids,cache),
                        "clean":sample(residual,strict,sigma,grids,cache)}
            if sigma==1.4:
                for name in ("core","edge","far"):
                    branches[name]=sample(volume,masks[name],sigma,[24],cache)
            for name,features in branches.items():
                for g,row in features.items():
                    key = f"{name}_grid{g}_sigma{sigma}"
                    if key not in outputs:
                        outputs[key] = np.empty((8,8,g**3),"f")
                    outputs[key][slot//8,slot%8] = row
    for key,b in outputs.items():
        if key!="motion":
            outputs[key] = preprocess_sequence(b,rows).mean(1)
        assert np.isfinite(outputs[key]).all()
    outputs["qc"]=np.array([*err,fd.mean(),strict.mean()])
    return outputs


def extract(sub):
    target = work/f"{sub}.npz"
    rows = [e for e in records if e["subject_id"]==sub]
    blocks = []
    with TemporaryDirectory() as tmp:
        for r in range(1,7):
            block = scan(sub,r,[e for e in rows if e["run_id"]==r],Path(tmp))
            blocks.append(block)
            print("scan verified",subjects.index(sub)+1,r,flush=True)
    np.savez(target,**{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
    print("checkpoint",subjects.index(sub)+1,flush=True)


def load_block(key):
    pieces=[]
    for sub in subjects:
        with np.load(work/f"{sub}.npz") as d:
            pieces.append(d[key])
    return np.concatenate(pieces)


def fit_controls(key):
    x = load_block(key)
    pred = np.full((5,len(y)),-1)
    for i,sp in enumerate(splits):
        tr,va = sp["train_idx"],sp["val_idx"]
        mu,sd = standardize(x,tr)
        a = ((x[tr]-mu)/sd).astype(float)
        b = ((x[va]-mu)/sd).astype(float)
        gram = a@a.T
        energy = np.trace(gram)/len(a)
        if energy==0:
            pred[i//6,va]=0
        else:
            model = SVC(kernel="precomputed",C=1/energy,random_state=0).fit(gram,y[tr])
            pred[i//6,va]=model.decision_function(b@a.T).argmax(1)
    assert (pred>=0).all()
    return pred


def replay(branch):
    out = {name:np.full((5,len(y)),-1) for name in ("independent","balanced","D5","specialist")}
    for name,indices in choices.items():
        block = load_block(branch+"_"+name)
        for i in indices:
            tr,va = splits[i]["train_idx"],splits[i]["val_idx"]
            base,balanced,p,confidence,_ = compute(block,tr,va)
            assert np.isfinite(confidence).all()
            groups = p.reshape(-1,8)
            routed = 7-confidence.reshape(-1,8)[:,::-1].argmin(1)
            final = groups.copy()
            for row,j in enumerate(routed):
                need = 2-np.bincount(np.delete(groups[row],j),minlength=4)
                peer = groups[row,7-j]
                if need[peer]==1 and (need>=0).all():
                    final[row,j]=peer
            for dest,values in zip(out.values(),(base,balanced,p,final.ravel())):
                assert (dest[i//6,va]==-1).all()
                dest[i//6,va]=values
            report["folds"].append(i)
            print("validated",branch,i,flush=True)
        del block
    assert all(np.isin(p,np.arange(4)).all() for p in out.values())
    return out


def run_controls():
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(extract,subjects))
    qc = load_block("qc").reshape(372,4)
    weights=np.random.default_rng(20261229).multinomial(62,np.ones(62)/62,20000)/62
    def stats(v):
        return dict(mean=float(v.mean()),seeds=v.mean(1).tolist(),
                    ci=np.quantile(weights@v.mean(0),[.025,.975]).tolist())
    def summary(p,base=None):
        result={}
        for name,mask in dict(overall=y>=0,arms=y>=2,legs=y<2,upper=y==3,forearm=y==2).items():
            score=(p[:,mask]==y[mask]).reshape(5,62,-1).mean(2)
            result[name]=stats(score)
            if base is not None:
                refscore=(base[:,mask]==y[mask]).reshape(5,62,-1).mean(2)
                result[name]["difference"]=stats(score-refscore)
        return result
    results=dict(subjects=62,runs=372,events=len(y),max_errors=qc[:,:2].max(0).tolist(),
                 mean_fd=float(qc[:,2].mean()),mask_range=[float(qc[:,3].min()),float(qc[:,3].max())])
    for key in ("motion","core_grid24_sigma1.4","edge_grid24_sigma1.4","far_grid24_sigma1.4"):
        results[key]=summary(fit_controls(key))
    reference=replay("reference")
    results["reference"]={k:summary(p) for k,p in reference.items()}
    previous=reference
    for branch in ("direct","masked","clean"):
        current=replay(branch)
        results[branch]={k:summary(p,reference[k]) for k,p in current.items()}
        results[branch+"_step"]={k:summary(p,previous[k]) for k,p in current.items()}
        previous=current
    assert len(report["folds"])==120
    (work/"controls.json").write_text(json.dumps(results,indent=2,allow_nan=False))


with threadpool_limits(1):
    run_controls()

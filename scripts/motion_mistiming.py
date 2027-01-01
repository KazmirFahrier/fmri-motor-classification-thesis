"""Negative timing controls. Keep extraction windows and labels fixed."""
def scan(sub,r,rows,temp):
    z,fd,_=trace(sub,r,temp)
    path=temp/"scan.nii.gz"
    stem=f"{sub}_ses-1_task-motor_run-{r}_space-T1w_desc-preproc_bold_denoised.nii.gz"
    assert fetch(f"{BUCKET}/derivatives/fmriprep/{sub}/{stem}",path)
    image=nib.load(str(path))
    assert image.shape[3]==232
    mask=tissue(sub,image)["strict"]
    x=np.asarray(image.dataobj,dtype="f")
    path.unlink()
    start=np.array([e["event_start"] for e in rows],int)
    times=start[:,None]+np.arange(11)
    idx=times[:,3:].ravel()
    signal=x[mask].T
    residual=np.zeros(mask.shape,"f")
    out={"motion":np.column_stack([z,fd])[times].reshape(8,-1)}
    cache={}
    for tag,offset in (("true",0),("early",-8),("late",8)):
        design=adjust(z,start,offset)
        inverse=np.linalg.pinv(design)
        out[tag+"_trace"]=(z-design@(inverse@z))[times].reshape(8,-1)
        adjusted=signal[idx]-design[idx].astype("f")@(inverse.astype("f")@signal)
        frames=[]
        for frame in adjusted:
            residual[mask]=frame
            frames.append(sample(residual,mask,1.4,[24],cache)[24])
        out[tag+"_image"]=preprocess_sequence(np.stack(frames).reshape(8,8,-1),rows).mean(1)
    return out


def extract(sub):
    blocks=[]
    with TemporaryDirectory() as folder:
        for r in range(1,7):
            rows=[e for e in records if e["subject_id"]==sub and e["run_id"]==r]
            blocks.append(scan(sub,r,rows,Path(folder)))
            print("scan",subjects.index(sub)+1,r,flush=True)
    out={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    with np.load(paths[sub]) as data:
        np.testing.assert_allclose(out.pop("motion"),data["motion"],atol=2e-5,rtol=2e-5)
    with np.load(protected_paths[sub]) as data:
        for a,b in (("true_trace","protected_motion"),("true_image","protected_grid24_sigma1.4")):
            np.testing.assert_allclose(out[a],data[b],atol=2e-5,rtol=2e-5)
    np.savez(work/(sub+".npz"),**out)
    print("verified",subjects.index(sub)+1,flush=True)


archived_load=load_block
def load_block(key):
    if key.startswith(("clean_","masked_","protected_")):
        return archived_load(key)
    items=[]
    for sub in subjects:
        with np.load(work/(sub+".npz")) as d:
            items.append(d[key])
    x=np.concatenate(items)
    assert len(x)==len(y) and np.isfinite(x).all()
    return x


with threadpool_limits(1):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(extract,subjects))
    result={}
    for kind in ("trace","image"):
        preds={tag:fit_controls(tag+"_"+kind) for tag in ("true","early","late")}
        if kind=="trace":
            np.testing.assert_allclose(summarize(preds["true"])["overall"]["seeds"],
                                       prior["preserved_motion"]["overall"]["seeds"])
        else:
            preds["ordinary"]=fit_controls("clean_grid24_sigma1.4")
            preds["masked"]=fit_controls("masked_grid24_sigma1.4")
        result[kind]={k:summarize(p,preds["true"]) for k,p in preds.items()}
        hits={k:(p==y).astype(float) for k,p in preds.items()}
        delta=hits["true"]-(hits["early"]+hits["late"])/2
        result[kind]["true_minus_mean_control"]=stats(delta.reshape(5,62,48).mean(2))
    (work/"mistiming.json").write_text(json.dumps(result,indent=2,allow_nan=False))

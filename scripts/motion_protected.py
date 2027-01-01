"""Control timing without conditioning the regression on event classes."""
def adjust(z,start):
    # Protect a smooth delayed response per onset, not a class template.
    t=np.arange(len(z))[:,None]-start[None,:]
    lag=np.arange(16)
    pulse=np.convolve(np.ones(8),lag**5*np.exp(-lag))[:16]
    design=np.where((t>=0)&(t<16),pulse[t.clip(0,15)],0.)
    design-=design.mean(0)
    assert np.linalg.matrix_rank(design)==8
    q=np.linalg.qr(design,mode="reduced")[0]
    orth=z-q@(q.T@z)
    np.testing.assert_allclose(q.T@orth,0,atol=1e-8)
    assert np.linalg.matrix_rank(orth)==np.linalg.matrix_rank(z)
    return orth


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
    times=(start[:,None]+np.arange(11)).ravel()
    assert len(times)==88 and times.max()<232
    orth=adjust(z,start)
    signal=x[mask].T
    def residual(design):
        coef=np.linalg.pinv(design).astype("f")@signal
        return signal[times]-design[times].astype("f")@coef
    real,protected=residual(z),residual(orth)
    a,b=np.zeros(mask.shape,"f"),np.zeros(mask.shape,"f")
    # The archived sampler keys by mask and sigma, not requested grid sizes.
    probe_cache,cache,blocks={},{},defaultdict(list)
    for i,t in enumerate(times):
        a[mask],b[mask]=real[i],protected[i]
        blocks["real"].append(sample(a,mask,1.4,[24],probe_cache)[24])
        blocks["masked"].append(sample(x[...,t],mask,1.4,[24],probe_cache)[24])
        for sigma,grids in [(1.1,[24]),(1.4,[24,32]),(1.8,[32])]:
            for g,v in sample(b,mask,sigma,grids,cache).items():
                blocks[f"grid{g}_sigma{sigma}"].append(v)
    out={}
    for key,frames in blocks.items():
        seq=preprocess_sequence(np.stack(frames).reshape(8,11,-1),rows)
        out["protected_"+key]=seq[:,3:].mean(1)
        if key in ("real","masked","grid24_sigma1.4"):
            for j in (0,4,8):
                out[f"protected_{key}_{j}"]=seq[:,j:j+3].mean(1)
    out["motion"]=np.column_stack([z,fd])[times].reshape(8,-1)
    # Apply the same temporal filter to nuisance traces as a negative control.
    preserved=z-orth@(np.linalg.pinv(orth)@z)
    out["protected_motion"]=preserved[times].reshape(8,-1)
    return out


def extract(sub):
    blocks=[]
    with TemporaryDirectory() as folder:
        for r in range(1,7):
            rows=[e for e in records if e["subject_id"]==sub and e["run_id"]==r]
            blocks.append(scan(sub,r,rows,Path(folder)))
            print("scan",subjects.index(sub)+1,r,flush=True)
    out={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    with np.load(paths[sub]) as prior:
        for k,refkey in [("motion","motion"),("protected_real","clean_grid24_sigma1.4"),
                         ("protected_masked","masked_grid24_sigma1.4")]:
            np.testing.assert_allclose(out.pop(k),prior[refkey],atol=2e-5,rtol=2e-5)
    np.savez(work/(sub+".npz"),**out)
    print("verified",subjects.index(sub)+1,flush=True)


def motion_window(j):
    x=load_block("motion").reshape(len(y),11,25)[:,j:j+3].reshape(len(y),-1)
    out=np.full((5,len(y)),-1)
    for i,sp in enumerate(splits):
        tr,va=sp["train_idx"],sp["val_idx"]
        mu,sd=standardize(x,tr)
        a,b=(x[tr]-mu)/sd,(x[va]-mu)/sd
        gram=a@a.T
        model=SVC(kernel="precomputed",C=len(a)/np.trace(gram),random_state=0)
        out[i//6,va]=model.fit(gram,y[tr]).decision_function(b@a.T).argmax(1)
    assert (out>=0).all()
    return out


with threadpool_limits(1):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(extract,subjects))
    result={"windows":{}}
    for name in ("masked","real","grid24_sigma1.4","motion"):
        preds=[motion_window(j) if name=="motion" else fit_controls(f"protected_{name}_{j}")
               for j in (0,4,8)]
        result["windows"][name]=[summarize(p,preds[0]) for p in preds]
    result["preserved_motion"]=summarize(fit_controls("protected_motion"))
    masked,clean,new=baseline("masked"),baseline("clean"),replay("protected")
    assert len(report["folds"])==90
    for k,base in (("masked",masked),("clean",clean)):
        result["vs_"+k]={m:summarize(v,base[m]) for m,v in new.items()}
    (work/"protected.json").write_text(json.dumps(result,allow_nan=False,indent=2))

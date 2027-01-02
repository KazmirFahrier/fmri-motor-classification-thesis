"""Separate region signals before any smoothing or intensity standardization."""
with TemporaryDirectory() as folder:
    path=Path(folder)/"atlas.nii.gz"
    path.write_bytes(base64.b64decode(ATLAS))
    atlas=nib.load(path)
    assert atlas.shape==brain.shape and np.allclose(atlas.affine,ref.affine)
    labels=np.asarray(atlas.dataobj).astype("u1")

regions=("motor","sensory","visual","boundary")
def scan(sub,r,temp):
    rows=[e for e in records if e["subject_id"]==sub and e["run_id"]==r]
    z,fd,_=trace(sub,r,temp)
    start=np.array([e["event_start"] for e in rows],int)
    times=start[:,None]+np.arange(11)
    idx=times[:,3:].ravel()
    orth=adjust(z,start,0)
    path=temp/"scan.nii.gz"
    stem=f"{sub}_ses-1_task-motor_run-{r}_space-T1w_desc-preproc_bold_denoised.nii.gz"
    assert fetch(f"{BUCKET}/derivatives/fmriprep/{sub}/{stem}",path)
    image=nib.load(str(path))
    masks=tissue(sub,image)
    codes=affine_transform(labels,masks["grid"],output_shape=image.shape[:3],order=0)
    x=np.asarray(image.dataobj,dtype="f")
    path.unlink()
    roi=dict(motor=np.isin(codes,[7,26]),sensory=codes==17,
             visual=np.isin(codes,[22,23,24,32,36,47,48]))
    roi={k:v&masks["strict"] for k,v in roi.items()}
    roi["boundary"]=masks["edge"]&~masks["strict"]
    out=dict(raw=np.column_stack([z,fd])[times].reshape(8,-1),
             overlap=np.mean(np.sum((z-orth)**2,axis=0)/np.sum(z**2,axis=0)))
    for k,mask in roi.items():
        data=x[mask].T
        frame=np.zeros(mask.shape,"f")
        cache={}
        for key,d in (("ordinary",z),("protected",orth)):
            residual=data[idx]-d[idx].astype("f")@(np.linalg.pinv(d).astype("f")@data)
            frames=[]
            for v in residual:
                frame[mask]=v
                frames.append(sample(frame,mask,1.4,[24],cache)[24])
            seq=np.stack(frames).reshape(8,8,-1)
            out[k+"_"+key]=preprocess_sequence(seq,rows).mean(1)
            assert np.isfinite(seq).all() and np.any(seq)
    print("scan",subjects.index(sub)+1,r,flush=True)
    return out


def extract(sub):
    with TemporaryDirectory() as folder:
        blocks=[scan(sub,r,Path(folder)) for r in range(1,7)]
    with np.load(paths[sub]) as prev:
        np.testing.assert_allclose(np.vstack([b["raw"] for b in blocks]),prev["motion"],atol=2e-5,rtol=2e-5)
    np.savez(work/(sub+".npz"),**{k:np.vstack([b[k] for b in blocks]) for k in blocks[0] if k!="raw"})
    print("verified",subjects.index(sub)+1,flush=True)


archive_reader=load_block
def load_block(key):
    if key.startswith(("protected_","clean_")):
        return archive_reader(key)
    pieces=[]
    for sub in subjects:
        with np.load(work/(sub+".npz")) as d:
            pieces.append(d[key])
    return np.vstack(pieces)


with threadpool_limits(1):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(extract,subjects))
    out={}
    gains={}
    for k in regions:
        a,b=[fit_controls(k+"_"+tag) for tag in ("ordinary","protected")]
        out[k]=dict(ordinary=summarize(a),protected=summarize(b,a))
        gains[k]=(b==y).astype(float)-(a==y)
    for k in ("visual","boundary","sensory"):
        out["motor_vs_"+k]=stats((gains["motor"]-gains[k]).reshape(5,62,48).mean(2))
    a,b=[fit_controls("protected_"+tag+"_4") for tag in ("real","grid24_sigma1.4")]
    gain=((b==y).astype(float)-(a==y)).reshape(5,62,48).mean((0,2))
    overlap=load_block("overlap").reshape(62,6).mean(1)
    out["bridge"]=association(overlap,gain)
    (work/"regions.json").write_text(json.dumps(out,allow_nan=False))

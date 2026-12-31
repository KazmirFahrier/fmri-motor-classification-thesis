"""Run matched rank placebo and strict anatomical tests on Kaggle."""
with TemporaryDirectory() as folder:
    path=Path(folder)/"atlas.nii.gz"
    path.write_bytes(base64.b64decode(ATLAS))
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
    img=nib.load(str(path))
    assert img.shape==ref.shape and np.allclose(img.affine,ref.affine)
    atlas=np.asarray(img.dataobj).astype("u1")


def scan(sub,r,rows,temp):
    z,fd,err=trace(sub,r,temp)
    path=temp/"scan.nii.gz"
    stem=f"{sub}_ses-1_task-motor_run-{r}_space-T1w_desc-preproc_bold_denoised.nii.gz"
    assert fetch(f"{BUCKET}/derivatives/fmriprep/{sub}/{stem}",path)
    image=nib.load(str(path))
    assert image.shape[3]==232
    strict,labels=tissue(sub,image)
    motor=strict & np.isin(labels,[7,26])
    sensor=motor | (strict & (labels==17))
    assert 0<motor.sum()<sensor.sum()<strict.sum()
    x=np.asarray(image.dataobj,dtype="f")
    path.unlink()
    start=np.array([e["event_start"] for e in rows],int)
    times=(start[:,None]+3+np.arange(8)).ravel()
    assert len(times)==64 and times.max()<232
    motion=np.column_stack([z,fd])[start[:,None]+np.arange(11)].reshape(8,-1)
    # Shift columns together to preserve rank, circular autocorrelation and covariance.
    shift=int(np.random.default_rng(20261231+6*subjects.index(sub)+r).integers(40,193))
    placebo=np.roll(z,shift,axis=0)
    assert np.linalg.matrix_rank(z)==np.linalg.matrix_rank(placebo)
    signal=x[strict].T
    def residual(design):
        coef=np.linalg.pinv(design).astype("f")@signal
        return signal[times]-design[times].astype("f")@coef
    real,sham=residual(z),residual(placebo)
    a,b=np.zeros(strict.shape,"f"),np.zeros(strict.shape,"f")
    cache,blocks={},defaultdict(list)
    for i,t in enumerate(times):
        a[strict],b[strict]=real[i],sham[i]
        for sigma,grids in [(1.1,[24]),(1.4,[24,32]),(1.8,[32])]:
            for g,v in sample(b,strict,sigma,grids,cache).items():
                blocks[f"shift_grid{g}_sigma{sigma}"].append(v)
        for label,mask in (("motor",motor),("combined",sensor)):
            for tag,volume in (("masked",x[...,t]),("clean",a)):
                blocks[f"roi_{label}_{tag}"].append(sample(volume,mask,1.4,[24],cache)[24])
        blocks["verify"].append(sample(a,strict,1.4,[24],cache)[24])
    out={k:preprocess_sequence(np.stack(v).reshape(8,8,-1),rows).mean(1) for k,v in blocks.items()}
    out["motion"]=motion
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
        np.testing.assert_allclose(out.pop("motion"),prior["motion"],atol=1e-5,rtol=1e-4)
        np.testing.assert_allclose(out.pop("verify"),prior["clean_grid24_sigma1.4"],atol=2e-5,rtol=2e-5)
    np.savez(work/(sub+".npz"),**out)
    print("verified",subjects.index(sub)+1,flush=True)


with threadpool_limits(1):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(extract,subjects))
    result={}
    for label in ("motor","combined"):
        a,b=[fit_controls(f"roi_{label}_{tag}") for tag in ("masked","clean")]
        result[label]=dict(masked=summarize(a),clean=summarize(b,a))
    masked,clean,shift=baseline("masked"),baseline("clean"),replay("shift")
    assert len(report["folds"])==90
    result["shift_vs_masked"]={k:summarize(p,masked[k]) for k,p in shift.items()}
    result["real_vs_shift"]={k:summarize(p,shift[k]) for k,p in clean.items()}
    (work/"timing.json").write_text(json.dumps(result,allow_nan=False,indent=2))

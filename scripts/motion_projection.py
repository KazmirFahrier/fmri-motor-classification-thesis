"""Held out motion matching and training only nuisance projection."""
motion=load_block("motion").astype(float)
assert motion.shape==(2976,275)
fd=motion.reshape(-1,11,25)[:,:,-1].mean(1)
# A fixed summary per event for matching. Compare direction and amplitude,
# not just total displacement. Matching never changes the fitted predictions.
trace_data=motion.reshape(-1,11,25)
features=np.column_stack([trace_data[:,:,:6].mean(1),
                          np.sqrt((trace_data[:,:,6:12]**2).mean(1)),fd])
chosen=np.zeros(len(y),bool)
distances=[]
for person in subjects:
    subject=np.flatnonzero(people==person)
    scales=np.maximum(features[subject].std(0),1e-10)
    for row in subject.reshape(6,8):
        arms=row[y[row]==2]
        upper=row[y[row]==3]
        assert len(arms)==len(upper)==2
        d=np.linalg.norm((features[arms,None,:]-features[upper])/scales,axis=2)
        i,j=np.unravel_index(d.argmin(),d.shape)
        chosen[[arms[i],upper[j]]]=True
        distances.append([d.mean(),d[i,j]])
assert chosen.sum()==744 and (y[chosen]>=2).all()


def balance(mask):
    a,b=[features[mask & (y==k)] for k in (2,3)]
    return ((a.mean(0)-b.mean(0))/np.maximum(np.sqrt((a.var(0)+b.var(0))/2),1e-10)).tolist()


def binary(A,B,tr,va):
    keep=y[tr]>=2
    a=A[keep]
    gram=a@a.T
    model=SVC(C=len(a)/np.trace(gram),kernel="precomputed",random_state=0)
    model.fit(gram,y[tr][keep])
    return model.predict(B@a.T)


def paired(p):
    correct=p==y
    def accuracy(mask):
        return correct[:,mask].reshape(5,62,-1).mean(2)
    all_arms=accuracy(y>=2)
    matched=accuracy(chosen)
    return dict(all_arms=stats(all_arms),matched=stats(matched),
                matched_minus_all=stats(matched-all_arms))


def new_predictions():
    return np.full((5,len(y)),-1)


def motion_decoder():
    p=new_predictions()
    for i,sp in enumerate(splits):
        tr,va=sp["train_idx"],sp["val_idx"]
        mu,sd=standardize(motion,tr)
        p[i//6,va]=binary((motion[tr]-mu)/sd,(motion[va]-mu)/sd,tr,va)
    return paired(p)


def project_and_audit(x,v,tr,va):
    # The basis and the diagnostic motion predictor see training rows only.
    train=motion[tr]
    scale=np.maximum(train.std(0),1e-10)
    m=(train-train.mean(0))/scale
    test=(motion[va]-train.mean(0))/scale
    if mode!="none":
        _,_,vt=np.linalg.svd(m,full_matrices=False)
        h=m@vt[:12].T
        if mode=="sham":
            rng=np.random.default_rng(20261231+int(va[0]))
            perm=np.stack([rng.permutation(row) for row in np.arange(len(tr)).reshape(-1,8)])
            h=h[perm.ravel()]
        cross=x.T@h
        assert np.linalg.matrix_rank(cross)==12
        basis=np.linalg.qr(cross,mode="reduced")[0]
        x=x-(x@basis)@basis.T
        v=v-(v@basis)@basis.T
        assert np.linalg.norm(x.T@h)<1e-8*np.linalg.norm(cross)
    gram=x@x.T
    penalty=np.trace(gram)/len(x)
    alpha=np.linalg.solve(gram+penalty*np.eye(len(x)),m)
    residual=test-(v@x.T)@alpha
    # replay groups folds by resolution, so identify seed by the actual split.
    seed=next(i//6 for i,sp in enumerate(splits) if sp["val_idx"] is va)
    assert (arm_pred[seed,va]==-1).all()
    arm_pred[seed,va]=binary(x,v,tr,va)
    errors[seed,va,0]=(residual**2).sum(1)
    errors[seed,va,1]=(test**2).sum(1)
    return x,v


with threadpool_limits(1):
    result=dict(pairs=int(chosen.sum()//2),distance=np.mean(distances,axis=0).tolist(),
                standardized_differences=dict(before=balance(y>=2),after=balance(chosen)),
                motion_only=motion_decoder())
    for source in ("masked","clean"):
        previous={}
        for mode in ("none","sham","project"):
            arm_pred=new_predictions()
            errors=np.full((5,len(y),2),np.nan)
            preds=baseline(source) if mode=="none" else replay(source)
            assert np.isfinite(errors).all() and (arm_pred>=0).all()
            energy=errors.reshape(5,62,48,2).sum(2)
            r2=1-energy[:,:,0]/energy[:,:,1]
            entry=dict(binary=paired(arm_pred),motion_r2=stats(r2),
                       matched_four_class={k:paired(p) for k,p in preds.items()},
                       scores={k:summarize(p) for k,p in preds.items()})
            for label,(ref,ref_arm,ref_r2) in previous.items():
                entry["vs_"+label]={k:summarize(p,ref[k]) for k,p in preds.items()}
                entry["vs_"+label]["motion_r2"]=stats(r2-ref_r2)
                for subset,mask in (("all_binary",y>=2),("matched_binary",chosen)):
                    delta=(arm_pred==y).astype(float)-(ref_arm==y)
                    entry["vs_"+label][subset]=stats(delta[:,mask].reshape(5,62,-1).mean(2))
            previous[mode]=(preds,arm_pred,r2)
            result[source+"_"+mode]=entry
            print("verified",source,mode,flush=True)
    assert len(report["folds"])==180
    (work/"projection.json").write_text(json.dumps(result,allow_nan=False,indent=2))

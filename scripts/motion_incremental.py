"""Participant cross fitting of motion and image classifiers on Kaggle."""
from sklearn.linear_model import LogisticRegression

motion=load_block("motion")
assert motion.shape==(2976,275)
qc=np.empty((62,6,4))
for i,sub in enumerate(subjects):
    with np.load(paths[sub]) as checkpoint:
        assert checkpoint["qc"].shape==(24,)
        qc[i]=checkpoint["qc"].reshape(6,4)
fd=qc[:,:,2]
np.testing.assert_allclose(fd.mean(),old["mean_fd"],atol=1e-10,rtol=0)
assert np.isfinite(fd).all() and (fd>=0).all()
# Independent of labels, complete runs only. Use fixed group sizes per subject.
low_run=np.argsort(fd,axis=1,kind="stable")[:,:2]
low_person=np.argsort(fd.mean(1),kind="stable")[:21]
events=np.arange(2976).reshape(62,6,8)
subsets=dict(all=events.reshape(62,48),
             quiet_runs=events[np.arange(62)[:,None],low_run].reshape(62,16),
             quiet_people=events[low_person].reshape(21,48))
rng=np.random.default_rng(20261231)
bootstrap={n:rng.multinomial(n,np.ones(n)/n,20000)/n for n in (62,21)}


def summary(v):
    assert v.ndim==2 and v.shape[0]==5 and np.isfinite(v).all()
    return dict(mean=float(v.mean()),seeds=v.mean(1).tolist(),
                ci=np.quantile(bootstrap[v.shape[1]]@v.mean(0),[.025,.975]).tolist())


def scores(data,tr,va,kind):
    mu,sd=standardize(data,tr)
    a=((data[tr]-mu)/sd).astype(float)
    b=((data[va]-mu)/sd).astype(float)
    gram=a@a.T
    # Add a nonlinear motion comparator with a fixed training scale.
    if kind=="rbf":
        energy=np.trace(gram)/len(a)
        def kernel(x):
            dist=np.square(x).sum(1)[:,None]+gram.diagonal()-2*(x@a.T)
            return np.exp(-np.maximum(dist,0)/(2*energy))
        train,test=kernel(a),kernel(b)
        c=1.
    else:
        train,test=gram,b@a.T
        c=len(a)/np.trace(gram) if kind=="motion" else 1e-4
    model=SVC(kernel="precomputed",C=c,decision_function_shape="ovo",random_state=0)
    model.fit(train,y[tr])
    return model.decision_function(test)


def features(data,tr,va):
    return np.column_stack([scores(v,tr,va,k) for k,v in data.items()])


def predictions():
    cols={"motion":slice(0,12),"masked":slice(12,18),"clean":slice(18,24),
          "motion_masked":slice(0,18),"motion_clean":np.r_[0:12,18:24]}
    probs={k:np.full((5,len(y),4),np.nan) for k in cols}
    # Fixed image grid avoids using any outer candidate selection in inner folds.
    data={"motion":motion,"rbf":motion,"masked":load_block("masked_grid24_sigma1.4"),
          "clean":load_block("clean_grid24_sigma1.4")}
    for i,sp in enumerate(splits):
        tr,va=sp["train_idx"],sp["val_idx"]
        design=np.full((len(y),24),np.nan)
        for inner in inner_splits(records,tr):
            a,b=inner["train_idx"],inner["val_idx"]
            check_split(records,a,b)
            assert np.array_equal(np.sort(np.r_[a,b]),tr)
            assert np.isnan(design[b]).all()
            design[b]=features(data,a,b)
        assert np.isfinite(design[tr]).all() and np.isnan(design[va]).all()
        design[va]=features(data,tr,va)
        mu,sd=standardize(design,tr)
        design=(design-mu)/sd
        for k,sel in cols.items():
            x=design[:,sel]
            model=LogisticRegression(C=1.,max_iter=2000).fit(x[tr],y[tr])
            assert model.n_iter_.max()<2000 and np.isnan(probs[k][i//6,va]).all()
            probs[k][i//6,va]=model.predict_proba(x[va])
        print("fusion fold",i,flush=True)
    for p in probs.values():
        np.testing.assert_allclose(p.sum(2),1)
        assert np.isfinite(p).all()
    return probs


def evaluate(probs):
    result={}
    for name,ix in subsets.items():
        part={}
        for group,mask in (("overall",y>=0),("arms",y>=2)):
            idx=ix[mask[ix]].reshape(len(ix),-1)
            def average(v):
                return v[:,idx].mean(2)
            acc={k:average((p.argmax(2)==y).astype(float)) for k,p in probs.items()}
            loss={k:average(-np.log(p[:,np.arange(len(y)),y].clip(1e-15,1))) for k,p in probs.items()}
            row={}
            for k in probs:
                row[k]=dict(accuracy=summary(acc[k]),log_loss=summary(loss[k]))
                if k.startswith("motion_"):
                    for b in ("motion",k.split("_")[1]):
                        row[k]["vs_"+b]=dict(accuracy_gain=summary(acc[k]-acc[b]),
                                              loss_reduction=summary(loss[b]-loss[k]))
            part[group]=row
        result[name]=part
    return result


with threadpool_limits(2):
    result=dict(fusion=evaluate(predictions()),benchmarks={},fd={})
    for name,ix in subsets.items():
        values=fd.ravel()[ix//8]
        result["fd"][name]=dict(people=len(ix),events=int(ix.size),mean=float(values.mean()),
                                maximum=float(values.max()))
    masked,clean=baseline("masked"),baseline("clean")
    assert len(report["folds"])==60
    for name,ix in subsets.items():
        part={}
        for m in masked:
            def acc(p):
                return (p[:,ix]==y[ix]).mean(2)
            a,b=acc(masked[m]),acc(clean[m])
            part[m]=dict(masked=summary(a),adjusted=summary(b),change=summary(b-a))
        result["benchmarks"][name]=part
    (work/"incremental.json").write_text(json.dumps(result,allow_nan=False,indent=2))

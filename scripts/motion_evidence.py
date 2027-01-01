"""Incremental value conditional on protected motion and cross time transfer."""
motion=load_block("motion")
saved=load_block("protected_motion")
imaging=load_block("protected_grid24_sigma1.4")
assert saved.shape==(2976,264) and motion.shape==(2976,275)
assert imaging.shape==(2976,13824)


def fusion():
    # Six pairwise margins per classifier. Both motion sets have linear and RBF probes.
    def design(tr,va):
        return np.column_stack([features({"motion":v,"rbf":v},tr,va) for v in (saved,motion)]
                               +[scores(imaging,tr,va,"image")])
    columns=dict(preserved=slice(0,12),both=slice(0,24),image=slice(24,30),
                 preserved_image=np.r_[0:12,24:30],both_image=slice(0,30))
    probs={k:np.full((5,len(y),4),np.nan) for k in columns}
    for i,sp in enumerate(splits):
        tr,va=sp["train_idx"],sp["val_idx"]
        x=np.full((len(y),30),np.nan)
        for inner in inner_splits(records,tr):
            a,b=inner["train_idx"],inner["val_idx"]
            check_split(records,a,b)
            assert np.array_equal(np.sort(np.r_[a,b]),tr) and np.isnan(x[b]).all()
            x[b]=design(a,b)
        assert np.isfinite(x[tr]).all() and np.isnan(x[va]).all()
        x[va]=design(tr,va)
        mu,sd=standardize(x,tr)
        x=(x-mu)/sd
        for key,col in columns.items():
            a=x[:,col]
            clf=LogisticRegression(C=1,max_iter=2000).fit(a[tr],y[tr])
            assert clf.n_iter_.max()<2000 and np.isnan(probs[key][i//6,va]).all()
            probs[key][i//6,va]=clf.predict_proba(a[va])
        print("fusion",i,flush=True)
    result={}
    for group,keep in dict(all=y>=0,arms=y>=2).items():
        def average(v):
            return v[:,keep].reshape(5,62,-1).mean(2)
        acc,loss={},{}
        row={}
        for k,p in probs.items():
            np.testing.assert_allclose(p.sum(2),1)
            acc[k]=average((p.argmax(2)==y).astype(float))
            loss[k]=average(-np.log(p[:,np.arange(len(y)),y].clip(1e-15,1)))
            row[k]=dict(accuracy=stats(acc[k]),log_loss=stats(loss[k]))
        for base in ("preserved","both"):
            key=base+"_image"
            for other in (base,"image"):
                row[key]["vs_"+other]=dict(accuracy_gain=stats(acc[key]-acc[other]),
                                            loss_reduction=stats(loss[other]-loss[key]))
        result[group]=row
    return result


def generalize():
    values={}
    for name,tag in [("ordinary","real"),("protected","grid24_sigma1.4"),
                     ("masked","masked"),("motion",None),("preserved",None)]:
        if tag:
            windows=[load_block(f"protected_{tag}_{j}") for j in (0,4,8)]
        else:
            data=motion if name=="motion" else saved
            windows=[data.reshape(len(y),11,-1)[:,j:j+3].reshape(len(y),-1) for j in (0,4,8)]
        out=np.full((5,3,3,len(y)),-1,dtype=np.int8)
        for i,sp in enumerate(splits):
            tr,va=sp["train_idx"],sp["val_idx"]
            out[i//6][:,:,va]=temporal_predictions(windows,tr,va,y[tr],y[va],4)
        assert (out>=0).all()
        values[name]=out.reshape(5,3,3,62,48).astype(bool)
        print("temporal",name,flush=True)
    return summarize_windows(values)


with threadpool_limits(2):
    refscore=summarize(fit_controls("protected_motion"))
    np.testing.assert_allclose(refscore["overall"]["seeds"],prior["preserved_motion"]["overall"]["seeds"])
    result=dict(fusion=fusion(),windows=generalize())
    (work/"evidence.json").write_text(json.dumps(result,allow_nan=False,indent=2))

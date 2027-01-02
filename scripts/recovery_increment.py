"""Conditional recovery and motion matched arm evaluation."""
from itertools import product

motion=load_block("motion")
saved=load_block("protected_motion")
ordinary=load_block("clean_grid24_sigma1.4")
protected=load_block("protected_grid24_sigma1.4")
assert ordinary.shape==protected.shape==(2976,13824)


def paired_indices():
    # Standardize each trace coordinate within person without using predictions.
    blocks=[]
    for data in (motion,saved):
        x=data.reshape(62,48,-1).astype(float)
        blocks.append(((x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-8)
                       /np.sqrt(x.shape[2])).reshape(len(y),-1))
    x=np.column_stack(blocks)
    pairs=[]
    for ix in np.arange(len(y)).reshape(-1,8):
        assert len(set(people[ix]))==len(set(runs[ix]))==1
        ab=np.array(list(product(ix[y[ix]==2],ix[y[ix]==3])))
        d=np.linalg.norm(x[ab[:,0]]-x[ab[:,1]],axis=1)
        pairs.append((ab[d.argmin()],d.min(),d.mean()))
    return np.stack([p[0] for p in pairs]).reshape(62,12),np.mean([p[1:] for p in pairs],axis=0)


def design(a,b):
    return np.column_stack([features({"motion":x,"rbf":x},a,b) for x in (saved,motion)]
                           +[scores(x,a,b,"image") for x in (ordinary,protected)])


def predict():
    cols=dict(motion=slice(24),ordinary=slice(24,30),protected=slice(30,36),
              base=slice(30),full=slice(36),prior=np.r_[0:24,30:36])
    p={k:np.full((5,len(y),4),np.nan) for k in cols}
    for i,sp in enumerate(splits):
        tr,va=sp["train_idx"],sp["val_idx"]
        x=np.full((len(y),36),np.nan)
        for inner in inner_splits(records,tr):
            a,b=inner["train_idx"],inner["val_idx"]
            check_split(records,a,b)
            assert np.array_equal(np.sort(np.r_[a,b]),tr) and np.isnan(x[b]).all()
            x[b]=design(a,b)
        assert np.isfinite(x[tr]).all() and np.isnan(x[va]).all()
        x[va]=design(tr,va)
        mu,sd=standardize(x,tr)
        x=(x-mu)/sd
        for k,c in cols.items():
            selected=x[:,c]
            model=LogisticRegression(C=1,max_iter=2000).fit(selected[tr],y[tr])
            assert model.n_iter_.max()<2000 and np.isnan(p[k][i//6,va]).all()
            p[k][i//6,va]=model.predict_proba(selected[va])
        print("fold",i,flush=True)
    for a in p.values():
        np.testing.assert_allclose(a.sum(2),1)
    np.testing.assert_allclose((p["prior"].argmax(2)==y).mean(),.8919354838709678,atol=1e-8)
    return p


def evaluate(p,ix):
    acc,loss={},{}
    for k,v in p.items():
        acc[k]=(v.argmax(2)[:,ix]==y[ix]).mean(2)
        loss[k]=-np.log(v[:,ix,y[ix]].clip(1e-15,1)).mean(2)
    out={k:dict(accuracy=stats(acc[k]),loss=stats(loss[k])) for k in p}
    for a,b in [("full","base"),("protected","ordinary"),("full","motion"),("full","prior")]:
        out[a+"_vs_"+b]=dict(gain=stats(acc[a]-acc[b]),reduction=stats(loss[b]-loss[a]))
    return out


with threadpool_limits(2):
    matched,d=paired_indices()
    p=predict()
    result=dict(all=evaluate(p,np.arange(len(y)).reshape(62,48)),
                arms=evaluate(p,np.flatnonzero(y>=2).reshape(62,24)),
                matched=evaluate(p,matched),distance_min_mean=d.tolist())
    (work/"recovery_increment.json").write_text(json.dumps(result,allow_nan=False))

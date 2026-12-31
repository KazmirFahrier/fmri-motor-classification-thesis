"""Common private feature reader and paired participant summaries."""
old = json.loads(next(root.rglob("controls.json")).read_text())
assert old["subjects"]==62 and old["events"]==2976
paths = {p.stem:p for p in root.rglob("sub-*.npz") if p.is_file() and p.stem in subjects}
assert sorted(paths)==subjects
weights = np.random.default_rng(20261231).multinomial(62,np.ones(62)/62,20000)/62


def load_block(key):
    pieces=[]
    for sub in subjects:
        file = work/(sub+".npz") if key.startswith("shift_") or key.startswith("roi") else paths[sub]
        with np.load(file) as d:
            pieces.append(d[key])
    x=np.concatenate(pieces)
    assert len(x)==2976 and np.isfinite(x).all()
    return x


def stats(v):
    assert v.shape==(5,62) and np.isfinite(v).all()
    return dict(mean=float(v.mean()),seeds=v.mean(1).tolist(),
                ci=np.quantile(weights@v.mean(0),[.025,.975]).tolist())


def summarize(pred,base=None,subset=None):
    result={}
    for label,mask in dict(overall=y>=0,arms=y>=2,legs=y<2,forearm=y==2,upper=y==3).items():
        if subset is not None:
            mask = mask & subset
        assert np.unique(mask.reshape(62,48).sum(1)).size==1
        def values(p):
            return (p[:,mask]==y[mask]).reshape(5,62,-1).mean(2)
        result[label]=stats(values(pred))
        if base is not None:
            result[label]["change"]=stats(values(pred)-values(base))
    return result


def baseline(branch):
    pred=replay(branch)
    for k,p in pred.items():
        for label,s in summarize(p).items():
            np.testing.assert_allclose(s["seeds"],old[branch][k][label]["seeds"],atol=1e-10,rtol=0)
    return pred

budgets={5:1}
report=dict(folds=[])
source,=Path("/kaggle/input").rglob("filters.json")
filters=json.loads(source.read_text())
vectors=np.array([filters["pooled"][k] for k in ("weights","shuffled")],dtype="f")
vectors-=vectors.mean(1,keepdims=True)
vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
assert np.isfinite(vectors).all()
grid_weights=np.array([0,.125,.25,.5,1.])
shape=(5,len(y))
pred={name:np.full(shape,-1) for name in ["D5","learned","protected","shuffled","fixed"]}
# INSERT
                score[test]=scores_by_method["D"]
                # Fit residuals using only calibration arm labels. Dual ridge
                # prediction is invariant to global scaling of the extra features.
                residual=t-(ac+z@delta_aligned)
                residual-=residual.mean()
                for channel,extra in enumerate(extras):
                    u=extra[va[arms]].astype(float)
                    center=u.mean(0)
                    u-=center
                    gram=u@u.T
                    penalty=np.trace(gram)/len(u)
                    assert penalty>0
                    alpha=np.linalg.solve(gram+penalty*np.eye(len(u)),residual)
                    correction[channel,test]=(extra[va[test]]-center)@(u.T@alpha)
    assert np.isfinite(score).all() and np.isfinite(correction).all()
    return base,score,correction

def decide(base,margin):
    return np.where(base>=2,np.where(margin>=0,2,3),base)

def evaluate_fold(i,block):
    sp=splits[i]
    fold=archive["folds"][i]
    tr,va=sp["train_idx"],sp["val_idx"]
    assert tr.tolist()==fold["train_idx"] and va.tolist()==fold["val_idx"]
    # Half splits cover every outer training participant exactly once.
    stats=np.zeros((2,len(grid_weights),2),int)
    used=[]
    for inner in inner_splits(records,tr,fold_count=2):
        a,b=inner["train_idx"],inner["val_idx"]
        assert set(a)|set(b)==set(tr)
        used.extend(b.tolist())
        base,m,aux=compute(block,a,b)
        ok=decide(base,m)==y[b]
        for channel in range(2):
            for j,w in enumerate(grid_weights):
                new=decide(base,m+w*aux[channel])==y[b]
                stats[channel,j]+=[int((new&~ok).sum()),int((ok&~new).sum())]
    assert sorted(used)==sorted(tr.tolist())
    def choose(channel,protect):
        helped,hurt=stats[channel].T
        gain=helped-hurt
        if protect:
            gain=np.where(hurt==0,gain,-1)
        return float(grid_weights[np.argmax(gain)])
    choices=dict(D5=0.,learned=choose(0,False),protected=choose(0,True),
                 shuffled=choose(1,False),fixed=.5)
    base,m,aux=compute(block,tr,va,fold)
    seed=i//6
    for key,w in choices.items():
        assert (pred[key][seed,va]==-1).all()
        pred[key][seed,va]=decide(base,m+w*aux[int(key=="shuffled")])
    report["folds"].append(dict(index=i,weights=choices,training_counts=stats.tolist()))
    save(f"validated {len(report['folds'])}/30")

with threadpool_limits(limits=3):
    for family in SOURCE_FAMILIES[:2]:
        for sigma,key in family["entries"]:
            grid=family["grid"]
            name=candidate_name(grid,sigma)
            indices=[i for i,f in enumerate(archive["folds"]) if f["selected_candidate"]==name]
            if not indices:
                continue
            paths=_gather(family["inputs"],family["path_filter"])
            block=np.empty((len(y),grid**3),dtype="f")
            extras=np.empty((2,len(y),grid**3),dtype="f")
            start=0
            for path in paths:
                with np.load(path) as data:
                    recs=json.loads(str(data["records_json"]))
                    seq=preprocess_sequence(data[key].astype("f"),recs)
                    end=start+len(recs)
                    assert records[start:end]==recs and np.array_equal(y[start:end],data["labels"])
                    assert seq.shape==(48,8,grid**3)
                    block[start:end]=seq.mean(1)
                    extras[:,start:end]=np.einsum("ijk,aj->aik",seq,vectors)
                    start=end
            assert start==len(y)
            for i in indices:
                evaluate_fold(i,block)
            del block,extras

assert sorted(f["index"] for f in report["folds"])==list(range(30))
assert all(np.isin(a,[0,1,2,3]).all() for a in pred.values())
p,=Path("/kaggle/input").rglob("boundary.json")
d5=json.loads(p.read_text())
base=pred["D5"]
ok=base==y
assert d5["stage"]=="complete" and np.array_equal(ok,d5["correct_counts"]["D5"])
assert np.array_equal(base[:,runs==6],np.array(d5["prefix_predictions"]["D5"])[:,runs==6])
frozen=np.array(prior["predictions"]["frozen"])
bad=(frozen==(y^1)).all(0)&(y>=2)
assert bad.sum()==139
rng=np.random.default_rng(20261214)
weights=rng.multinomial(62,np.ones(62)/62,size=20000)/62
def ci(a):
    return [float(a.mean()),*np.percentile(weights@a,[2.5,97.5]).tolist()]
report["results"]={}
for key,value in pred.items():
    correct=value==y
    assert np.array_equal(value[base<2],base[base<2])
    result=dict(nonzero=sum(f["weights"][key]>0 for f in report["folds"]),
        seeds=correct.mean(1).tolist(),fixed=int((bad&correct.all(0)).sum()),
        helped=int((correct&~ok).sum()),hurt=int((ok&~correct).sum()),
        distinct_hurt=int((ok&~correct).any(0).sum()),
        always_correct_hurt=int((ok.all(0)&~correct.all(0)).sum()),
        always_correct_lost_all=int((ok.all(0)&~correct.any(0)).sum()),
        d5_always_wrong_fixed=int(((~ok).all(0)&correct.all(0)).sum()))
    for metric,mask in dict(overall=y>=0,arms=y>=2,forearm=y==2,upper=y==3,
                            first_arms=(runs==1)&(y>=2),run6=runs==6).items():
        def per(a):
            return np.array([a[:,mask&(people==who)].mean() for who in np.unique(people)])
        v=per(correct)
        result[metric]=dict(accuracy=ci(v),gain=ci(v-per(ok)))
    report["results"][key]=result
report["stage"]="complete"
(work/"residual.json").write_text(json.dumps(report,allow_nan=False,indent=2))

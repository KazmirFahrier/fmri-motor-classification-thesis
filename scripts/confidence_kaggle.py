"""Sections inserted by build_confidence.py into the frozen replay."""
budgets={5:1}
report=dict(folds=[])
shape=(5,len(y))
pred=np.full(shape,-1)
confidence=np.full(shape,np.nan)
arm_score=np.full(shape,np.nan)
# INSERT
    assert np.isfinite(score).all()
    final=np.where(base>=2,np.where(score>=0,2,3),base)
    pairwise[:,-1]=score
    margins=np.full((len(va),4,4),np.inf)
    for col,(a,b) in enumerate(combinations(range(4),2)):
        margins[:,a,b]=pairwise[:,col]
        margins[:,b,a]=-pairwise[:,col]
    return final,margins[np.arange(len(va)),final].min(1),np.abs(score)


def evaluate_fold(i,block):
    sp=splits[i]
    fold=archive["folds"][i]
    tr,va=sp["train_idx"],sp["val_idx"]
    assert tr.tolist()==fold["train_idx"] and va.tolist()==fold["val_idx"]
    s=i//6
    assert (pred[s,va]==-1).all()
    pred[s,va],confidence[s,va],arm_score[s,va]=compute(block,tr,va,fold)
    report["folds"].append(i)
    save(f"validated {len(report['folds'])}/30")

# INSERT
assert sorted(report["folds"])==list(range(30))
assert np.isin(pred,np.arange(4)).all() and np.isfinite(confidence).all()
p,=Path("/kaggle/input").rglob("boundary.json")
d5=json.loads(p.read_text())
ok=pred==y
assert d5["stage"]=="complete" and np.array_equal(ok,d5["correct_counts"]["D5"])
assert np.array_equal(pred[:,runs==6],np.array(d5["prefix_predictions"]["D5"])[:,runs==6])
frozen=np.array(prior["predictions"]["frozen"])
bad=(frozen==(y^1)).all(0)&(y>=2)
assert bad.sum()==139
idx=np.array([sorted(np.flatnonzero((people==person)&(runs==r)),
                     key=lambda j:float(records[j]["event_start"]))
              for person in np.unique(people) for r in range(1,7)])
assert idx.shape==(372,8) and np.array_equal(np.sort(idx.ravel()),np.arange(len(y)))
rng=np.random.default_rng(20261214)
weights=rng.multinomial(62,np.ones(62)/62,size=20000)


def summarize(accept,mask):
    def counts(a):
        return (a&mask)[:,idx].reshape(5,62,48).sum((0,2))
    total=counts(np.ones_like(ok))
    kept=counts(accept)
    hit=counts(accept&ok)
    correct=counts(ok)
    draws=weights@kept
    assert draws.min()>0
    acc=(weights@hit)/draws
    delta=acc-(weights@correct)/(weights@total)
    return dict(n=int(total.sum()),kept=int(kept.sum()),correct_kept=int(hit.sum()),
                correct_deferred=int((correct-hit).sum()),
                errors_deferred=int((total-kept-correct+hit).sum()),
                coverage=float(kept.sum()/total.sum()),accuracy=float(hit.sum()/kept.sum()),
                ci=np.quantile(acc,[.025,.975]).tolist(),
                delta_ci=np.quantile(delta,[.025,.975]).tolist(),
                seed_accuracy=[float(row[m&mask].mean()) for row,m in zip(ok,accept)])


groups=dict(overall=y>=0,arms=y>=2,forearm=y==2,upper=y==3,legs=y<2,
            first=runs==1,later=runs>1,last=runs==6,persistent=bad)
report["results"]={}
for method,scores in [("minimum",confidence),("arm",np.where(pred>=2,arm_score,np.inf))]:
    rank=np.argsort(np.argsort(-scores[:,idx],axis=2,kind="stable"),axis=2)
    for k in ([8,7,6,5,4] if method=="minimum" else [7]):
        accept=np.zeros_like(ok)
        accept[:,idx]=rank<k
        if method=="arm":
            accept|=pred<2
        else:
            assert (accept[:,idx].sum(2)==k).all()
        report["results"][method+str(k)]={name:summarize(accept,m) for name,m in groups.items()}
save("complete")
(work/"confidence.json").write_text(json.dumps(report,indent=2,allow_nan=False))

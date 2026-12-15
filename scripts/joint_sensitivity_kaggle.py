"""Secondary checks with models held fixed."""
qc=~np.isin(people,excluded)
assert qc.sum()==60*48
assert (joint==y).sum()==13558 and (veto==y).sum()==13459
groups=[g for g,pair in validate_groups(y,records) if runs[g[0]]==6]
assert len(groups)==124 and sorted(sum(groups,[]))==np.flatnonzero(runs==6).tolist()
def exact_null(p):
    # Conditional reference, not refitting or permuting training data.
    hist=Counter({0:1})
    for g in groups:
        a=int((p[:,g]==y[g]).sum())
        b=int((p[:,g]==(y[g]^2)).sum())
        out=Counter()
        for prev,n in hist.items():
            out[prev+a]+=n
            out[prev+b]+=n
        hist=out
    assert sum(hist.values())==2**124
    actual=int((p[:,runs==6]==y[runs==6]).sum())
    return dict(observed=actual/2480,expected=sum(k*n for k,n in hist.items())/2**124/2480,
                upper_tail=sum(n for k,n in hist.items() if k>=actual)/2**124)
rng=np.random.default_rng(20261215)
w=rng.multinomial(60,np.ones(60)/60,size=50000)/60
def qc_report(p,q):
    def score(a):
        return (a[:,qc]==y[qc]).reshape(5,60,48).mean((0,2))
    delta=score(p)-score(q)
    return dict(accuracy=float(score(p).mean()),gain=float(delta.mean()),
                ci=np.quantile(w@delta,[.025,.975]).tolist(),
                fixed=int(((p==y)&(q!=y)&qc).sum()),lost=int(((p!=y)&(q==y)&qc).sum()))
for key,p,q in [("joint",joint,frozen),("veto",veto,pred)]:
    report[key]=dict(qc60=qc_report(p,q),schedule=exact_null(p))
save("complete")
(work/"sensitivity.json").write_text(json.dumps(report,allow_nan=False,indent=2))

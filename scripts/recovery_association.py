"""Equal weight per motion column, then per run and participant."""
def association(overlap,gain):
    from scipy.stats import rankdata
    n=len(gain)
    assert overlap.shape==gain.shape==(n,) and np.all((overlap>=0)&(overlap<=1.000001))
    rng=np.random.default_rng(20270102)
    ix=rng.integers(n,size=(20000,n))
    def summary(value,dist):
        assert np.isfinite(dist).all()
        return dict(estimate=float(value),ci=np.quantile(dist,[.025,.975]).tolist())
    def corr(x,y):
        a,b=[rankdata(t,axis=-1) for t in (x,y)]
        a-=a.mean(-1,keepdims=True)
        b-=b.mean(-1,keepdims=True)
        return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
    return dict(n=n,overlap=summary(overlap.mean(),overlap[ix].mean(1)),
                gain=summary(gain.mean(),gain[ix].mean(1)),
                spearman=summary(corr(overlap,gain),corr(overlap[ix],gain[ix])))

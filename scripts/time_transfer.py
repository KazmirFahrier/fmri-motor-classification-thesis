"""Train at each window and evaluate all windows on held out people."""
def temporal_predictions(windows, tr, va, source_y, target_y, classes):
    from sklearn.preprocessing import StandardScaler
    result=np.empty((3,3,len(va)),bool)
    for i,window in enumerate(windows):
        scale=StandardScaler().fit(window[tr])
        a=scale.transform(window[tr]).astype(float)
        gram=a@a.T
        c=len(a)/np.trace(gram)
        assert np.isfinite(c) and c>0
        model=SVC(kernel="precomputed",C=c,random_state=0)
        model.fit(gram,source_y)
        np.testing.assert_array_equal(model.classes_,np.arange(classes))
        for j,test in enumerate(windows):
            b=scale.transform(test[va]).astype(float)
            result[i,j]=model.decision_function(b@a.T).argmax(1)==target_y
    return result


def summarize_windows(values):
    # Arrays: repeats or directions, train time, test time, subject, event.
    n=values["motion"].shape[3]
    w=np.random.default_rng(20270101).multinomial(n,np.ones(n)/n,20000)/n
    def summary(v):
        x=v.mean((0,2))
        return dict(mean=float(x.mean()),repeats=v.mean((1,2)).tolist(),
                    ci=np.quantile(w@x,[.025,.975]).tolist())
    def change(a):
        return a[:,1,1].astype(float)-a[:,0,0]
    out={}
    for name,v in values.items():
        out[name]=dict(matrix=[[summary(v[:,i,j]) for j in range(3)] for i in range(3)],
                       middle_minus_early=summary(change(v)),
                       interaction=summary(change(v)-change(values["motion"])))
    return out

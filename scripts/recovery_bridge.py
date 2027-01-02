overlaps=[]
def record_overlap(z,orth):
    overlaps.append(np.mean(np.sum((z-orth)**2,axis=0)/np.sum(z**2,axis=0)))


def bridge(ids,fetch):
    assert len(set(ids))==len(ids)==100
    train,test=partition(100)
    assert len(train)==60 and len(test)==40 and not np.intersect1d(train,test).size
    data={k:[] for k in ("ordinary","protected","motion","preserved")}
    for i,subject in enumerate(sorted(ids),1):
        record=fetch(subject)
        if not isinstance(record,list) or len(record)!=2:
            raise RuntimeError("Input gate failed at position "+str(i))
        for k in data:
            data[k].append(np.stack([r[k][1] for r in record]))
        if i%5==0:
            print("verified",i,flush=True)
    overlap=np.array(overlaps).reshape(100,2)[test]
    y=np.unique(Y,return_inverse=True)[1].reshape(2,10)
    hits={}
    for k,v in data.items():
        x=np.stack(v)
        scores=[]
        for src in (0,1):
            a=x[train,src].reshape(600,-1)
            b=x[test,1-src].reshape(400,-1)
            from sklearn.preprocessing import StandardScaler
            scaler=StandardScaler().fit(a)
            a=scaler.transform(a).astype(float)
            b=scaler.transform(b).astype(float)
            gram=a@a.T
            model=SVC(kernel="precomputed",C=len(a)/np.trace(gram),random_state=0)
            model.fit(gram,np.tile(y[src],60))
            pred=model.decision_function(b@a.T).argmax(1)
            scores.append((pred==np.tile(y[1-src],40)).reshape(40,10).mean(1))
        hits[k]=np.stack(scores)
    for k,v in dict(ordinary=.545,protected=.49375,motion=.1775,preserved=.19375).items():
        np.testing.assert_allclose(hits[k].mean(),v,atol=1e-8)
    gain=hits["protected"]-hits["ordinary"]
    out=dict(overall=association(overlap.mean(1),gain.mean(0)),
             directions=[association(overlap[:,1-src],gain[src]) for src in (0,1)],
             accuracy={k:v.mean(1).tolist() for k,v in hits.items()})
    Path("bridge.json").write_text(json.dumps(out,allow_nan=False))

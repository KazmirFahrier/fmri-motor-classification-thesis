"""Regional features. Use only calibration labels in all fits and weights."""
assert ok.sum()==13231 and np.isfinite(arm_score).all()
assert np.isin(pred,np.arange(4)).all()
assert np.array_equal((arm_score[pred>=2]>=0),pred[pred>=2]==2)
regions=["L_pre","L_post","L_SMA","R_pre","R_post","R_SMA"]
methods=["mean","curve","map","time_map","gradient"]
evidence={k:np.full((len(y),6),np.nan) for k in methods}
personal=np.full(len(y),np.nan)
def gram(x):
    x=x.reshape(48,-1).astype(float)
    return x@x.T/x.shape[1]

def kernels(seq,mask):
    x=seq[:,:,mask]
    avg=x.mean(1)
    positions=np.full(mask.size,-1)
    positions[mask]=np.arange(mask.sum())
    grid=positions.reshape(32,32,32)
    edges=[]
    for axis in range(3):
        g=np.moveaxis(grid,axis,0)
        a,b=g[:-1],g[1:]
        take=(a>=0)&(b>=0)
        edges.append(avg[:,a[take]]-avg[:,b[take]])
    dx=np.concatenate(edges,axis=1)
    assert dx.shape[1]>0
    return [gram(avg.mean(1)),gram(x.mean(2)),gram(avg),gram(x),gram(dx)]

def ridge(K,cal,test,labels):
    A=K[np.ix_(cal,cal)]
    B=K[np.ix_(test,cal)]
    center=A.mean(0)
    A=A-center[None]-center[:,None]+center.mean()
    B=B-B.mean(1,keepdims=True)-center[None]+center.mean()
    penalty=np.trace(A)/len(cal)
    assert penalty>0
    return B@np.linalg.solve(A+penalty*np.eye(len(cal)),np.where(labels==2,1.,-1.))

paths=_gather(SOURCE_FAMILIES[1]["inputs"],"ns32")
assert len(paths)==62
with threadpool_limits(limits=2):
    for index,sub in enumerate(np.unique(people)):
        ids=np.flatnonzero(people==sub)
        r=runs[ids]
        path,=[p for p in paths if p.name==sub+".npz"]
        with np.load(path) as f:
            rec=json.loads(str(f["records_json"]))
            assert [records[j] for j in ids]==rec and np.array_equal(y[ids],f["labels"])
            seq=preprocess_sequence(f["sigma1p4_offset_3_length_8_sequence"].astype("f"),rec)
        assert seq.shape==(48,8,32768) and np.isfinite(seq).all()
        roi=masks(sub)
        assert len(roi)==6 and min(m.sum() for m in roi)>=2
        bank=np.array([kernels(seq,m) for m in roi]).transpose(1,0,2,3)
        for run in range(1,7):
            test=np.flatnonzero(r==run)
            other=np.flatnonzero(r!=run)
            cal=other[y[ids[other]]>=2]
            cal_y=y[ids[cal]]
            assert len(test)==8 and len(cal)==20 and not np.isin(cal,test).any()
            scores=[]
            losses=[]
            for K in bank.reshape(-1,48,48):
                scores.append(ridge(K,cal,test,cal_y))
                held=np.full(len(cal),np.nan)
                for inner in np.unique(r[cal]):
                    m=r[cal]==inner
                    held[m]=ridge(K,cal[~m],cal[m],cal_y[~m])
                losses.append(np.mean((held-np.where(cal_y==2,1.,-1.))**2))
            scores=np.array(scores)
            for k,v in zip(methods,scores.reshape(5,6,8)):
                evidence[k][ids[test]]=v.T
            w=np.maximum(0,1-np.array(losses))
            personal[ids[test]]=np.average(scores,axis=0,weights=w if w.sum()>0 else None)
        print("verified",index+1,flush=True)

def summary(v):
    return dict(mean=float(v.mean()),ci=np.quantile(weights@v/62,[.025,.975]).tolist())
def binary(s):
    arm=y>=2
    return ((s[arm]>=0)==(y[arm]==2)).reshape(62,24).mean(1)
def evaluate(new,mask):
    right=new==y
    def by_person(a):
        return a[:,mask].reshape(5,62,-1).mean((0,2))
    return dict(accuracy=summary(by_person(right)),delta=summary(by_person(right)-by_person(ok)),
                fixed=int((right&~ok&mask).sum()),lost=int((~right&ok&mask).sum()))
report["binary"]={}
report["fusion"]={}
with threadpool_limits(limits=2):
    for j,region in enumerate(regions+["average"]):
        vals={k:binary(v[:,j] if j<6 else v.mean(1)) for k,v in evidence.items()}
        report["binary"][region]={k:dict(accuracy=summary(v),vs_mean=summary(v-vals["mean"]),
                vs_map=summary(v-vals["map"])) for k,v in vals.items()}
    equal=np.mean(list(evidence.values()),axis=(0,2))
    report["weighting"]=dict(equal=summary(binary(equal)),personal=summary(binary(personal)),
                             difference=summary(binary(personal)-binary(equal)))
    for name,s in dict(D5=np.zeros(len(y)),**{k:v.mean(1) for k,v in evidence.items()},
                       equal=equal,personal=personal).items():
        assert np.isfinite(s).all()
        out=np.where(pred>=2,np.where(arm_score+.25*s>=0,2,3),pred)
        assert np.array_equal(out[pred<2],pred[pred<2])
        report["fusion"][name]={k:evaluate(out,m) for k,m in
            dict(overall=y>=0,arms=y>=2,forearm=y==2,upper=y==3,last=runs==6).items()}
save("complete")
(work/"detail.json").write_text(json.dumps(report,indent=2,allow_nan=False))

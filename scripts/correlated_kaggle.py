def measure(block,va,s):
    # Descriptive only. Templates exclude the run being described.
    for person in np.unique(people[va]):
        ids=va[people[va]==person]
        maps=block[ids].astype(float)
        maps-=maps.mean(1,keepdims=True)
        for run in range(1,7):
            test=runs[ids]==run
            templates=np.stack([maps[(~test)&(y[ids]==c)].mean(0) for c in range(4)])
            for c in range(4):
                use=test&(y[ids]==c)
                a=maps[use]
                assert len(a)==2
                spatial[s,ids[use],0]=cosine(a,a[::-1])
                spatial[s,ids[use],1]=cosine(a,templates[c][None])
                spatial[s,ids[use],2]=cosine(a,templates[c^1][None])

# ANALYSIS
import base64,csv,hashlib,zlib
payload=zlib.decompress(base64.b64decode("PRIVATE_PAYLOAD"))
report["input_sha256"]=hashlib.sha256(payload).hexdigest()
tsv,fd=json.loads(payload)
demo={row["participant_id"]:row for row in csv.DictReader(tsv.splitlines(),delimiter="\t")}
subjects=np.unique(people)
assert len(subjects)==62 and np.isfinite(spatial).all()
age=np.array([float(demo.get(p,{}).get("age","nan")) for p in subjects])
sex=np.array([demo.get(p,{}).get("sex","") for p in subjects])
female=np.where(np.isin(sex,["F","M"]),(sex=="F").astype(float),np.nan)
motion=np.full((len(y),3),np.nan)
for name,events in fd.items():
    person=name.split("_")[0]
    run=int(name.split("-")[-1])
    for tr,c,*values in events:
        j,=np.flatnonzero((people==person)&(runs==run)&(y==c)&
                          (np.array([float(r["event_start"]) for r in records])==tr))
        motion[j]=values
assert np.isfinite(motion[:,0]).sum()==248
# Sort by person, movement, run and chronological occurrence.
pair=idx[:,:4]
first=np.take_along_axis(pair,np.argsort(y[pair],axis=1),axis=1).reshape(62,6,4).transpose(0,2,1)
assert np.array_equal(y[first],np.broadcast_to(np.arange(4)[None,:,None],first.shape))
second=mirror[first]
a=(~ok[:,first]).astype(float)
b=(~ok[:,second]).astype(float)
both=a*b
clean=(1-a)*(1-b)
assert both.sum()==289
report["participants"]=dict(n=62,age_range=[float(np.nanmin(age)),float(np.nanmax(age))],female=int((sex=="F").sum()),
                            demographic_records=int(np.isfinite(age+female).sum()))
def estimate(x):
    assert x.shape==(weights.shape[1],)
    valid=np.isfinite(x)
    assert valid.sum()>1
    w=weights[:,valid]
    w=w[w.sum(1)>0]
    boot=(w@x[valid])/w.sum(1)
    return dict(mean=float(x[valid].mean()),n=int(valid.sum()),ci=np.quantile(boot,[.025,.975]).tolist())

def association(x,z):
    valid=np.isfinite(x+z)
    x,z=x[valid],z[valid]
    def stat(w):
        mx=w@x
        mz=w@z
        return (w@(x*z)-mx*mz)/np.sqrt((w@(x*x)-mx**2)*(w@(z*z)-mz**2))
    w=weights[:,valid]
    draws=stat(w/w.sum(1,keepdims=True))
    return dict(n=len(x),r=float(np.corrcoef(x,z)[0,1]),ci=np.nanquantile(draws,[.025,.975]).tolist())

def pair_mean(x):
    return (x[:,first]+x[:,second])/2
features=dict(similarity=spatial[:,first,0],intended=pair_mean(spatial[:,:,1]),
              rival=pair_mean(spatial[:,:,2]),coherence=pair_mean(quality[:,:,0]),
              amplitude=pair_mean(quality[:,:,2]),
              amplitude_gap=np.abs(quality[:,first,2]-quality[:,second,2]))
features["separation"]=features["intended"]-features["rival"]
def contrast(x,positive,negative):
    # Equal weight per eligible movement within person; pool repeated fits within movement.
    def avg(m):
        n=(m*np.isfinite(x)).sum((0,3))
        return np.divide(np.nansum(m*x,axis=(0,3)),n,out=np.full_like(n,np.nan,dtype=float),where=n>0)
    diff=avg(positive)-avg(negative)
    valid=np.isfinite(diff).any(1)
    if valid.sum()<5:
        return dict(n=int(valid.sum()))
    per_person=np.full(len(subjects),np.nan)
    per_person[valid]=np.nanmean(diff[valid],axis=1)
    return estimate(per_person)

with threadpool_limits(limits=2):
    for name,sel in [("all",slice(None)),("arms",slice(2,4)),("legs",slice(0,2))]:
        x=a[:,:,sel]
        z=b[:,:,sel]
        same=x*z
        different=x*(z.sum(-1,keepdims=True)-z)/5
        reduce=lambda v:v.mean((0,2,3))
        rate=reduce(same)
        same_error=pred[:,first][:,:,sel]==pred[:,second][:,:,sel]
        def matched(v):
            return contrast(v[:,:,sel],same,clean[:,:,sel])
        report[name]=dict(both=int(same.sum()),same_wrong_label=int((same*same_error).sum()),
            same_run=estimate(rate),different_run=estimate(reduce(different)),
            excess=estimate(reduce(same-different)),
            run1_excess=estimate(reduce(same[:,:,:,:1])-reduce(same[:,:,:,1:])),
            matched={k:matched(v) for k,v in features.items()},
            participant=dict(age=association(age,rate),recorded_female=association(female,rate),
                stability=association(reduce(features["similarity"][:,:,sel]),rate),
                separation=association(reduce(features["separation"][:,:,sel]),rate),
                coherence=association(reduce(features["coherence"][:,:,sel]),rate)))
    report["motion"]={}
    for j,key in enumerate(["fd","delayed_fd","dvars"]):
        v=pair_mean(np.broadcast_to(motion[:,j],shape))
        report["motion"][key]=contrast(v,both,clean)
    report["motion"]["both"]=int((np.isfinite(v)*both).sum())
    report["motion"]["clean"]=int((np.isfinite(v)*clean).sum())
save("complete")
(work/"correlated.json").write_text(json.dumps(report,indent=2,allow_nan=False))

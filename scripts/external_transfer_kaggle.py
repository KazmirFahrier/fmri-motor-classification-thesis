budgets={5:1}
shape=(5,len(y))
report=dict(folds=[])
source,=Path("/kaggle/input").rglob("filters.json")
filters=json.loads(source.read_text())
methods={k:np.array(filters[k]["weights"],dtype="f") for k in ["ds000114","ds005366","pooled"]}
methods["shuffled"]=np.array(filters["pooled"]["shuffled"],dtype="f")
methods["window"]=None
pred={name:np.full(shape,-1) for name in [*methods,"window5","pooled5","shuffled5"]}
vote=np.full(shape,-1)

# INSERT
                idx=va[test]
                assert (pred[method+"5"][seed,idx]==-1).all()
                pred[method+"5"][seed,idx]=np.where(base[test]>=2,np.where(scores_by_method["D"]>=0,2,3),base[test])
# INSERT
with threadpool_limits(limits=3):
    for family in SOURCE_FAMILIES[:2]:
        grid=family["grid"]
        for sigma,key in family["entries"]:
            name=candidate_name(grid,sigma)
            indices=[i for i,f in enumerate(archive["folds"]) if f["selected_candidate"]==name]
            if not indices:
                continue
            paths=_gather(family["inputs"],family["path_filter"])
            blocks={m:np.empty((len(y),grid**3),dtype="f") for m in methods}
            start=0
            for path in paths:
                with np.load(path) as data:
                    recs=json.loads(str(data["records_json"]))
                    seq=preprocess_sequence(data[key].astype("f"),recs)
                    end=start+len(recs)
                    assert records[start:end]==recs and np.array_equal(y[start:end],data["labels"])
                    assert seq.shape==(48,8,grid**3)
                    for m,vec in methods.items():
                        blocks[m][start:end]=seq.mean(1) if vec is None else np.einsum("ijk,j->ik",seq,vec)
                    start=end
            assert start==len(y)
            for i in indices:
                for method in ["window","ds000114","ds005366","pooled","shuffled"]:
                    frozen=pred[method]
                    evaluate(i,blocks[method])
                report["folds"].append(i)
                save(f"validated {len(report['folds'])}/30")
            del blocks
assert sorted(report["folds"])==list(range(30))
assert all(np.isin(v,[0,1,2,3]).all() for v in pred.values())
assert np.array_equal(pred["window"],prior["predictions"]["frozen"])
p,=Path("/kaggle/input").rglob("boundary.json")
d5=json.loads(p.read_text())
assert d5["stage"]=="complete" and np.array_equal(pred["window5"]==y,d5["correct_counts"]["D5"])
assert np.array_equal(pred["window5"][:,runs==6],np.array(d5["prefix_predictions"]["D5"])[:,runs==6])
w=np.random.default_rng(20261214).multinomial(62,np.ones(62)/62,size=20000)/62
def ci(values):
    return [float(values.mean()),*np.percentile(w@values,[2.5,97.5]).tolist()]
bad=(pred["window"]==(y^1)).all(0)&(y>=2)
assert bad.sum()==139
report["results"]={}
for key,value in pred.items():
    ref="window5" if key.endswith("5") else "window"
    ok=value==y
    before=pred[ref]==y
    result=dict(reference=ref,seeds=ok.mean(1).tolist(),persistent_fixed=int((bad&ok.all(0)).sum()),
                helped=int((ok&~before).sum()),hurt=int((before&~ok).sum()))
    for metric,mask in dict(overall=y>=0,arms=y>=2,forearm=y==2,upper=y==3,
                            first_arms=(runs==1)&(y>=2),run6=runs==6).items():
        def per(a):
            return np.array([a[:,mask&(people==s)].mean() for s in np.unique(people)])
        v=per(ok)
        result[metric]=dict(accuracy=ci(v),gain=ci(v-per(before)))
        if key.startswith("pooled"):
            result[metric]["vs_shuffled"]=ci(v-per(pred[key.replace("pooled","shuffled")]==y))
    report["results"][key]=result
report["stage"]="complete"
(work/"transfer.json").write_text(json.dumps(report,allow_nan=False,indent=2))

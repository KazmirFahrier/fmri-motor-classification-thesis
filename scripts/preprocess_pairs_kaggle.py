"""Linear transforms commute with averaging the eight lags. Verify via replay."""
predictions={k:np.full(shape,-1) for k in
             ("replay","whole_center","half_center","half_linear","alternating_linear")}


def transforms(data,va):
    times=np.array([records[j]["event_start"] for j in va],float)
    keys=run_keys([records[j] for j in va])
    groups=np.array([sorted(np.flatnonzero(keys==key),key=lambda j:times[j])
                     for key in np.unique(keys)])
    assert groups.shape[1]==8 and np.all(np.diff(times[groups],axis=1)>0)
    halves=groups.reshape(-1,4)
    alternating=groups.reshape(-1,4,2).transpose(0,2,1).reshape(-1,4)
    for name,windows,linear in [("replay",groups,True),("whole_center",groups,False),
                                ("half_center",halves,False),("half_linear",halves,True),
                                ("alternating_linear",alternating,True)]:
        result=np.empty_like(data)
        for row in windows:
            x=data[row].astype(float)
            x-=x.mean(0)
            if linear:
                t=times[row]-times[row].mean()
                x-=np.outer(t,(t@x)/(t@t))
            result[row]=x
        yield name,result

# ANALYSIS
assert all(np.isin(p,np.arange(4)).all() for p in predictions.values())
assert ok.sum()==13231
report["replay_mismatches"]=int((predictions.pop("replay")!=pred).sum())
assert report["replay_mismatches"]<=15
left=idx[:,:4]
left=np.take_along_axis(left,np.argsort(y[left],axis=1),axis=1)
mirror=np.empty(len(y),int)
mirror[idx]=idx[:,::-1]
left=left.reshape(62,6,4).transpose(0,2,1)
right=mirror[left]
assert np.array_equal(y[left],y[right]) and np.all(y[left]==np.arange(4)[None,:,None])
report["results"]={}
def estimate(values):
    return dict(mean=float(values.mean()),ci=np.quantile(weights@values/62,[.025,.975]).tolist())

with threadpool_limits(limits=2):
    for group,sel in [("arms",slice(2,4)),("legs",slice(0,2)),("all",slice(None))]:
        table={}
        for key,out in dict(original=pred,**predictions).items():
            error=(out!=y).astype(float)
            a=error[:,left[:,sel]]
            b=error[:,right[:,sel]]
            same=a*b
            other=a*(b.sum(-1,keepdims=True)-b)/5
            reduce=lambda x:x.mean((0,2,3))
            acc=1-reduce((a+b)/2)
            excess=reduce(same-other)
            if key=="original":
                if group=="arms":
                    assert same.sum()==149
                baseline=acc,excess
            table[key]=dict(accuracy=estimate(acc),same=estimate(reduce(same)),
                            other=estimate(reduce(other)),excess=estimate(excess),
                            acc_delta=estimate(acc-baseline[0]),excess_delta=estimate(excess-baseline[1]),
                            seed_excess=(same-other).mean((1,2,3)).tolist(),
                            both=int(same.sum()))
        report["results"][group]=table
save("complete")
(work/"pairs.json").write_text(json.dumps(report,indent=2,allow_nan=False))

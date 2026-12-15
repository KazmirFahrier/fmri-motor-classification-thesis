"""Analysis appended to the confidence replay by build_specialist.py."""
assert np.isfinite(personal_scores).all()
# Stable ranking retains earlier events when tied.
rank=np.argsort(np.argsort(-confidence[:,idx],axis=2,kind="stable"),axis=2)
route=np.zeros_like(ok)
route[:,idx]=rank==7
mirror=np.empty(len(y),int)
mirror[idx]=idx[:,::-1]
assert np.array_equal(mirror[mirror],np.arange(len(y)))
assert (route[:,idx].sum(2)==1).all()
assert not (route&route[:,mirror]).any()
peer=pred[:,mirror]
own=personal_scores.argmax(2)
paired=(personal_scores+personal_scores[:,mirror]).argmax(2)
# Independent check using only predictions at the other seven positions.
counts=np.eye(4,dtype=int)[pred[:,idx]].sum(2)
remaining=2-counts[:,:,None,:]+np.eye(4,dtype=int)[pred[:,idx]]
missing=np.full_like(pred,-1)
missing[:,idx]=np.where((remaining>=0).all(3),remaining.argmax(3),-1)
rules=dict(D5=pred,consensus=np.where(peer==paired,peer,pred),
           mirror=peer,personal=own,paired=paired,
           count_check=np.where(peer==missing,peer,pred),
           unanimous=np.where((peer==missing)&(peer==paired)&(peer==own),peer,pred))
outputs={key:np.where(route,value,pred) for key,value in rules.items()}
# Only scoring and audit below this point use target labels.
assert np.array_equal(y[mirror],y)
assert (np.sort(y[idx],axis=1)==np.repeat(np.arange(4),2)).all()
assert (ok.sum(),(route&ok).sum(),(route&~ok).sum())==(13231,1340,520)
groups=dict(overall=y>=0,arms=y>=2,upper=y==3,forearm=y==2,legs=y<2,
            first=runs==1,last=runs==6,persistent=bad,routed=route)


def summarize(out,mask):
    right=out==y
    def counts(a):
        return (a&mask)[:,idx].reshape(5,62,48).sum((0,2))
    total=counts(np.ones_like(ok))
    hit=counts(right)
    change=hit-counts(ok)
    def ci(values):
        return np.quantile((weights@values)/(weights@total),[.025,.975]).tolist()
    return dict(n=int(total.sum()),correct=int(hit.sum()),accuracy=float(hit.sum()/total.sum()),
                ci=ci(hit),delta_ci=ci(change),net=int(change.sum()),
                fixed=int(counts(right&~ok).sum()),lost=int(counts(ok&~right).sum()),
                changed=int(counts(out!=pred).sum()),people_better=int((change>0).sum()),
                people_worse=int((change<0).sum()),
                seed_accuracy=[float(a[b].mean()) for a,b in zip(right,np.broadcast_to(mask,shape))])


report["results"]={}
with threadpool_limits(limits=2):
    for name,out in outputs.items():
        assert np.isin(out,np.arange(4)).all() and np.array_equal(out[~route],pred[~route])
        report["results"][name]={key:summarize(out,m) for key,m in groups.items()}
        print(name,report["results"][name]["overall"],flush=True)
save("complete")
(work/"specialist.json").write_text(json.dumps(report,indent=2,allow_nan=False))

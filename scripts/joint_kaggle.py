"""Frozen quota and mirror check, before and after regional evidence."""
mirror=np.empty(len(y),int)
mirror[idx]=idx[:,::-1]
assert np.isfinite(leg_competition).all() and np.isfinite(personal).all()

def decode(margin):
    label=np.where(margin>=0,2,3)
    chosen=np.where(pred>=2,label,pred)
    against_legs=np.where(label==2,leg_competition[:,:,0],leg_competition[:,:,1])
    strength=np.where(pred>=2,np.minimum(np.abs(margin),against_legs),confidence)
    return chosen,strength

def correct(base,strength):
    rank=np.argsort(np.argsort(-strength[:,idx],axis=2,kind="stable"),axis=2)
    route=np.zeros_like(ok)
    route[:,idx]=rank==7
    assert (route[:,idx].sum(2)==1).all()
    counts=np.eye(4,dtype=int)[base[:,idx]].sum(2)
    remaining=2-counts[:,:,None,:]+np.eye(4,dtype=int)[base[:,idx]]
    missing=np.full_like(base,-1)
    missing[:,idx]=np.where((remaining>=0).all(3),remaining.argmax(3),-1)
    peer=base[:,mirror]
    proposal=np.where(route&(peer==missing),peer,base)
    # Require the regional score on the routed event to support an arm swap.
    swap=(base>=2)&(proposal>=2)&(base!=proposal)
    support=np.where(personal>=0,2,3)
    veto=np.where(swap&(support!=proposal),base,proposal)
    return proposal,veto,route

original,strength=decode(arm_score)
assert np.array_equal(original,pred) and np.array_equal(strength,confidence)
frozen,veto,old_route=correct(original,strength)
regional,new_strength=decode(arm_score+.25*personal)
joint,joint_veto,new_route=correct(regional,new_strength)
fixed_route,_,_=correct(regional,strength)
assert np.array_equal(y[mirror],y) and np.array_equal(np.sort(y[idx]),np.tile(np.repeat(np.arange(4),2),(372,1)))
assert (frozen==y).sum()==13496 and ((frozen!=y)&ok).sum()==3
assert (regional==y).sum()==13281 and ((regional!=y)&ok).sum()==52
report["rerouted"]=int((new_route&~old_route).sum())
def compare(out,ref,mask):
    a,b=out==y,ref==y
    assert np.unique(np.unique(people[mask],return_counts=True)[1]).size==1
    def per_person(v):
        return v[:,mask].reshape(5,62,-1).mean((0,2))
    change=per_person(a)-per_person(b)
    return dict(accuracy=summary(per_person(a)),delta=summary(change),
                changed=int(((out!=ref)&mask).sum()),fixed=int((a&~b&mask).sum()),
                lost=int((b&~a&mask).sum()),better=int((change>0).sum()),worse=int((change<0).sum()),
                seed_accuracy=a[:,mask].mean(1).tolist())
groups=dict(overall=y>=0,arms=y>=2,forearm=y==2,upper=y==3,first=runs==1,last=runs==6)
report["results"]={}
with threadpool_limits(limits=2):
    for key,out,base in [("original",pred,pred),("frozen",frozen,pred),("veto",veto,pred),
                         ("regional",regional,pred),("joint",joint,regional),
                         ("fixed_route",fixed_route,regional),("joint_veto",joint_veto,regional)]:
        assert np.isin(out,np.arange(4)).all()
        report["results"][key]={name:{group:compare(out,ref,m) for group,m in groups.items()}
            for name,ref in dict(vs_frozen=frozen,vs_base=base,vs_D5=pred).items()}
save("complete")
(work/"joint.json").write_text(json.dumps(report,indent=2,allow_nan=False))

import torch
import torch.nn.functional as F
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
budgets={5:1}
report=dict(folds=[])
shape=(5,len(y))
frozen=np.full(shape,-1)
vote=frozen.copy()
pred={name:frozen.copy() for name in ["contrast","identity","specific","blend","D5","blend5"]}
seen=np.zeros(shape,int)

def representations(x,v,tr,seed):
    # Dual linear embeddings. No validation rows participate in fitting.
    mask=y[tr]>=2
    who=people[tr][mask]
    target=np.where(y[tr][mask]==2,1.,-1.)
    z=x[mask]
    gram=z@z.T/z.shape[1]
    cross=v@z.T/z.shape[1]
    subjects=np.unique(who)
    group=(subjects[:,None]==who[None,:]).astype(float)
    assert (group.sum(1)==24).all()
    group/=24
    def remove(basis):
        # Project out the span of the specified training participant templates.
        b=basis@gram
        w=np.linalg.pinv(b@basis.T,rcond=1e-7)@b
        return gram-b.T@w,cross-(cross@basis.T)@w
    def ridge(pair):
        k,h=pair
        a=np.linalg.solve(k+np.eye(len(k)),target)
        return h@a
    identity=ridge(remove(group-group.mean(0)))
    specific=ridge(remove(group))
    # Contrast matching classes across distinct participants, excluding
    # same participant pairs from both positives and negatives.
    torch.manual_seed(20261214+seed)
    g=torch.tensor(gram,dtype=torch.float32)
    valid=torch.tensor(who[:,None]!=who[None,:])
    positive=valid & torch.tensor(target[:,None]==target[None,:])
    weights=positive.float()/positive.sum(1,keepdim=True)
    layer=torch.nn.Linear(len(g),16,bias=False)
    opt=torch.optim.AdamW(layer.parameters(),lr=.002)
    for step in range(16):
        opt.zero_grad()
        emb=F.normalize(layer(g),dim=1)
        logits=(emb@emb.T/.2).masked_fill(~valid,-1e4)
        loss=-(weights*F.log_softmax(logits,dim=1)).sum(1).mean()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    with torch.no_grad():
        a=F.normalize(layer(g),dim=1)
        b=F.normalize(layer(torch.tensor(cross,dtype=g.dtype)),dim=1)
        direction=(a[target>0].mean(0)-a[target<0].mean(0))/2
        contrast=(b@direction).numpy()
    return dict(contrast=contrast,identity=identity,specific=specific)

# INSERT
    features=representations(x,v,tr,i)
    learned=np.mean(list(features.values()),axis=0)
    features["blend"]=.75*margin+.25*learned
    for key,value in features.items():
        assert np.isfinite(value).all()
        pred[key][seed,va]=np.where(base>=2,np.where(value>=0,2,3),base)
# INSERT
                idx=va[test]
                seen[seed,idx]+=1
                d5=scores_by_method["D"]
                for key,value in [("D5",d5),("blend5",.75*d5+.25*learned[test])]:
                    assert np.isfinite(value).all()
                    pred[key][seed,idx]=np.where(base[test]>=2,np.where(value>=0,2,3),base[test])
# INSERT
require(np.array_equal(frozen,prior['predictions']['frozen']),'Frozen mismatch')
require((seen==1).all() and len(report['folds'])==30,'Coverage mismatch')
p,=Path('/kaggle/input').rglob('boundary.json')
old=json.loads(p.read_text())
require(old["stage"]=="complete","Incomplete D5")
require(np.array_equal(pred["D5"]==y,old["correct_counts"]["D5"]),"D5 replay failed")
require(np.array_equal(pred["D5"][:,runs==6],np.asarray(old["prefix_predictions"]["D5"])[:,runs==6]),"Run 6 mismatch")
pred["frozen"]=frozen
rng=np.random.default_rng(20261214)
weights=rng.multinomial(62,np.ones(62)/62,size=20000)/62
def ci(a):
    return [float(a.mean()),*np.percentile(weights@a,[2.5,97.5]).tolist()]
def per(ok,mask):
    return np.array([ok[:,mask&(people==s)].mean() for s in np.unique(people)])
persistent=((frozen==(y^1)).all(0))&(y>=2)
assert persistent.sum()==139
results={}
for key,a in pred.items():
    assert (a>=0).all() and (a[frozen<2]==frozen[frozen<2]).all()
    ok=a==y
    ref=pred["D5"] if key=="blend5" else frozen
    result=dict(overall_seeds=ok.mean(1).tolist(),
                fixed_all=int((ok.all(0)&persistent).sum()),
                lost_all=int(((~ok).all(0)&(frozen==y).all(0)).sum()),
                helped=int((ok&(ref!=y)).sum()),hurt=int(((~ok)&(ref==y)).sum()))
    for name,mask in dict(overall=y>=0,arms=y>=2,upper=y==3,forearm=y==2,
                          first=(runs==1)&(y>=2),chronological=runs==6,
                          chronological_arms=(runs==6)&(y>=2)).items():
        z=per(ok,mask)
        result[name]=dict(accuracy=ci(z),gain=ci(z-per(ref==y,mask)))
    results[key]=result
report.update(results=results,primary="blend5 vs D5 overall",stage="complete")
(work/"results.json").write_text(json.dumps(report,allow_nan=False,indent=2))
print("Complete; frozen and D5 replay passed",flush=True)

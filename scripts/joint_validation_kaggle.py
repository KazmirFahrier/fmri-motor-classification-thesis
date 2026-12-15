"""Post discovery checks on fixed predictions, not a new cohort."""
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, matthews_corrcoef, f1_score
from collections import Counter
assert len(np.unique(people))==62 and len(y)==2976
for seed in range(5):
    test=[]
    for fold in splits[6*seed:6*seed+6]:
        tr,va=fold["train_idx"],fold["val_idx"]
        assert not set(people[tr])&set(people[va])
        test.extend(va)
    assert sorted(test)==list(range(len(y)))

# Independent scalar implementation of both decisions; no labels used.
def verify(use_regional):
    answer=pred.copy()
    for s in range(5):
        for row in idx:
            ranks=[]
            for j in row:
                score=confidence[s,j]
                if use_regional and pred[s,j] in (2,3):
                    margin=arm_score[s,j]+personal[j]/4
                    choice=2 if margin>=0 else 3
                    answer[s,j]=choice
                    score=min(abs(margin),leg_competition[s,j,choice-2])
                ranks.append(score)
            pos=min(range(8),key=lambda k:(ranks[k],-k))
            j=row[pos]
            other=answer[s,row[7-pos]]
            hist=Counter(answer[s,row[k]] for k in range(8) if k!=pos)
            if any(hist[c]+int(c==other)!=2 for c in range(4)):
                continue
            if not use_regional and min(other,answer[s,j])>=2:
                if other!=(2 if personal[j]>=0 else 3):
                    continue
            answer[s,j]=other
    return answer

assert np.array_equal(verify(True),joint) and np.array_equal(verify(False),veto)
assert (joint==y).sum()==13558 and (veto==y).sum()==13459
assert not np.any(ok&(veto!=y))
subjects=np.unique(people)
bins=np.searchsorted(subjects,people)
assert np.all(np.bincount(bins)==48)
rng=np.random.default_rng(20261215)
draws=rng.multinomial(62,np.full(62,1/62),size=50000)/62
def ci(x):
    return np.quantile(x,[.025,.975]).tolist()
def person_hits(p,mask):
    hits=np.bincount(bins[mask],weights=(p[:,mask]==y[mask]).sum(0))
    n=np.bincount(bins[mask])*5
    assert n.min()==n.max() and n.min()>0
    return hits/n

def describe(p,mask):
    v=person_hits(p,mask)
    return dict(mean=float(v.mean()),ci=ci(draws@v),median=float(np.median(v)),
                seeds=(p[:,mask]==y[mask]).mean(1).tolist())

def paired(p,q,mask):
    v=person_hits(p,mask)-person_hits(q,mask)
    better=int((v>0).sum())
    worse=int((v<0).sum())
    delta=draws@v
    leave=(v.sum()-v)/61
    return dict(gain=float(v.mean()),ci=ci(delta),better=better,worse=worse,
                ties=62-better-worse,leave_one_range=[float(leave.min()),float(leave.max())],
                seed_gain=((p[:,mask]==y[mask]).mean(1)-(q[:,mask]==y[mask]).mean(1)).tolist(),
                fixed=int(((p==y)&(q!=y)&mask).sum()),lost=int(((p!=y)&(q==y)&mask).sum()))

def test(p,q):
    # Integer net decisions avoid floating point ties in sign swaps.
    net=np.bincount(bins,weights=(p==y).sum(0)-(q==y).sum(0)).astype(int)
    active=net[net!=0]
    # Exact distribution under participant level prediction exchangeability.
    dist=Counter({0:1})
    for val in active.tolist():
        tmp=Counter()
        for t,n in dist.items():
            tmp[t+val]+=n
            tmp[t-val]+=n
        dist=tmp
    return dict(swap_p=sum(n for t,n in dist.items() if abs(t)>=abs(net.sum()))/2**len(active),
                sign_p=float(binomtest(int((active>0).sum()),len(active)).pvalue),
                simultaneous_ci=np.quantile(draws@net/240,[.0125,.9875]).tolist())

report["models"]={}
report["comparisons"]={}
groups=dict(overall=y>=0,arms=y>=2,first=runs==1,last=runs==6,
            forearm=y==2,upper=y==3,left=y==0,right=y==1)
with threadpool_limits(limits=2):
    for name,p in dict(D5=pred,specialist=frozen,joint=joint,veto=veto).items():
        truth=np.tile(y,5)
        model=dict(metrics={k:describe(p,m) for k,m in groups.items()},
                   confusion=confusion_matrix(truth,p.ravel()).tolist(),
                   macro_f1=float(f1_score(truth,p.ravel(),average="macro")),
                   mcc=float(matthews_corrcoef(truth,p.ravel())))
        harm=(p!=y)&ok
        people_harmed=int(len(np.unique(people[harm.any(0)])))
        model.update(distinct_harmed_events=int(harm.any(0).sum()),people_harmed=people_harmed)
        report["models"][name]=model
    for name,p,q in [("joint_vs_specialist",joint,frozen),("veto_vs_D5",veto,pred),
                     ("joint_vs_D5",joint,pred),("veto_vs_specialist",veto,frozen),
                     ("joint_vs_veto",joint,veto)]:
        report["comparisons"][name]={k:paired(p,q,m) for k,m in groups.items()}
    tests=dict(joint_vs_specialist=test(joint,frozen),veto_vs_D5=test(veto,pred))
    for field in ("swap_p","sign_p"):
        lo,hi=sorted(tests.values(),key=lambda t:t[field])
        lo["holm_"+field]=min(1.,2*lo[field])
        hi["holm_"+field]=max(lo["holm_"+field],hi[field])
    report["tests"]=tests
report["veto_harm_upper_if_iid"]=1-.05**(1/62)
report["independent_decisions_verified"]=True
save("complete")
(work/"validation.json").write_text(json.dumps(report,indent=2,allow_nan=False))

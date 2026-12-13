"""Kaggle only. Frozen arm gate, paired contrast and shared response ablation."""
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

work = Path('/kaggle/working')
require(work.is_dir() and Path('/kaggle/input').is_dir(), 'Requires Kaggle')
source = list(Path('/kaggle/input').rglob('prediction_recovery.json'))
require(len(source)==1,'Missing archive')
archive = json.loads(source[0].read_text())
records = archive['records']
require(record_digest(records)=='dcd2b3e38162626aff399cda855b409ed9acb5d1bc052744501e7a94afca9289'
        and len(archive['folds'])==30,'Unexpected archive')
splits = outer_splits(records)
y = np.array([r['class_id'] for r in records])
people = np.array([r['subject_id'] for r in records])
runs = np.array([r['run_id'] for r in records])
methods = ['frozen','paired','specific']
pred = {m:np.full((5,len(y)),-1) for m in methods}
report = dict(primary='specific minus frozen on true arm events, original predicted arm gate',
              ablation='specific minus paired',folds=[])
def save(stage):
    report['stage'] = stage
    tmp = work/'movement.tmp'
    tmp.write_text(json.dumps(report,allow_nan=False))
    tmp.replace(work/'movement.json')
    print(stage,flush=True)

def specialist(x,v,train,project):
    # Only training labels enter the matched pairs, shared basis and midpoint.
    yt = y[train]
    midpoint = x[yt>=2].mean(0)
    index = defaultdict(lambda: [[] for _ in range(4)])
    for j,i in enumerate(train):
        index[people[i],runs[i]][yt[j]].append(j)
    ix = np.array([index[k] for k in sorted(index)])
    require(ix.shape==(len(train)//8,4,2),'Training design mismatch')
    if project:
        # One arm vs leg pattern per training subject, averaged across six runs.
        contrasts = (x[ix[:,2:]].mean((1,2))-x[ix[:,:2]].mean((1,2)))
        subj = np.array([k[0] for k in sorted(index)])
        shared = np.array([contrasts[subj==s].mean(0) for s in np.unique(subj)])
        eig,u = np.linalg.eigh(shared@shared.T)
        require(eig[-5]>1e-10,'Insufficient nuisance rank')
        basis = (u[:,-5:].T@shared)/np.sqrt(eig[-5:,None])
        np.testing.assert_allclose(basis@basis.T,np.eye(5),atol=1e-6)
    # All four forearm versus upper arm comparisons in each training run.
    delta = (x[ix[:,2]][:,:,None,:]-x[ix[:,3]][:,None,:,:]).reshape(-1,x.shape[1])/2
    if project:
        delta -= (delta@basis.T)@basis
    z = np.concatenate([delta,-delta])
    target = np.repeat([1,-1],len(delta))
    clf = SVC(C=1e-4,kernel='precomputed',random_state=0).fit(z@z.T,target)
    w = clf.dual_coef_[0]@z[clf.support_]
    if project:
        require(np.linalg.norm(basis@w)<1e-6,'Shared directions retained')
    return (v-midpoint)@w

def evaluate(i,block):
    fold = archive['folds'][i]
    sp = splits[i]
    tr,va = sp['train_idx'],sp['val_idx']
    check_split(records,tr,va)
    require(sp['split']==fold['split'] and tr.tolist()==fold['train_idx'] and
            va.tolist()==fold['val_idx'],'Split changed')
    scores = svm_scores(block,y,tr,va)
    base = scores.argmax(1)
    require(base.tolist()==fold['independent'] and
            np.allclose(scores,fold['decision_scores'],rtol=0,atol=1e-5),'Replay failed')
    mu,sd = standardize(block,tr)
    x = ((block[tr]-mu)/sd).astype(float)
    v = ((block[va]-mu)/sd).astype(float)
    require((pred['frozen'][i//6,va]==-1).all(),'Repeated event')
    pred['frozen'][i//6,va] = base
    out = dict(split=sp['split'],candidate=fold['selected_candidate'],idx=va.tolist())
    for name in methods[1:]:
        margin = specialist(x,v,tr,name=='specific')
        require(np.isfinite(margin).all(),'Invalid margin')
        pred[name][i//6,va] = np.where(base>=2,np.where(margin>=0,2,3),base)
        out[name] = margin.tolist()
    report['folds'].append(out)
    save(f'Validated {len(report["folds"])}/30')

with threadpool_limits(limits=3):
    for family in SOURCE_FAMILIES[:2]:
        grid = family['grid']
        for sigma,key in family['entries']:
            name = candidate_name(grid,sigma)
            indices = [i for i,f in enumerate(archive['folds']) if f['selected_candidate']==name]
            if not indices:
                continue
            block,labels,recs = load_and_preprocess(family['inputs'],key,grid**3,family['path_filter'])
            require(recs==records and np.array_equal(labels,y),'Records changed')
            for i in indices:
                evaluate(i,block)
            del block

require(all((p>=0).all() for p in pred.values()),'Missing predictions')
base = pred['frozen']
arm = y>=2
stable = arm & (base==(y^1)).all(0)
keys = [(r['subject_id'],r['run_id'],r['event_start']) for r in records]
lookup = {k:i for i,k in enumerate(keys)}
mirror = np.array([lookup[s,r,224-t] for s,r,t in keys])
pairs = stable & (base==y).all(0)[mirror]
require(stable.sum()==139 and pairs.sum()==67,'Subset mismatch')
ids = np.unique(people)
draw = np.random.default_rng(20261212).integers(len(ids),size=(20000,len(ids)))
def contrast(p,b,mask):
    delta = (p==y).astype(float)-(b==y)
    d = np.array([delta[:,mask&(people==s)].mean() for s in ids])
    return dict(delta=float(d.mean()),ci=np.quantile(d[draw].mean(1),[.025,.975]).tolist(),
                seeds=delta[:,mask].mean(1).tolist(),better=int((d>0).sum()),worse=int((d<0).sum()))
summary = {}
for name,p in pred.items():
    ok = p==y
    require(np.array_equal(base>=2,p>=2),'Gate changed')
    summary[name] = dict(arm=float(ok[:,arm].mean()),all_accuracy=float(ok.mean()),
        recall=[float(ok[:,y==c].mean()) for c in range(4)],
        arm_swaps=int(((p==(y^1))&arm).sum()),
        rescued=int((ok&(base!=y)&arm).sum()),lost=int((~ok&(base==y)&arm).sum()),
        persistent_fixed_all=int(ok[:,stable].all(0).sum()),
        matched_fixed=int(ok[:,pairs].sum()),mirror_lost=int((~ok[:,mirror[pairs]]).sum()),
        vs_frozen=contrast(p,base,arm),run1=contrast(p,base,arm&(runs==1)),
        later=contrast(p,base,arm&(runs!=1)))
summary['specific_vs_paired'] = contrast(pred['specific'],pred['paired'],arm)
report['summary'] = summary
report['predictions'] = {k:p.tolist() for k,p in pred.items()}
print(json.dumps(summary),flush=True)
save('complete')

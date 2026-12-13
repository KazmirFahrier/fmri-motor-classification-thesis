"""Kaggle only. Average discrete outcomes, never ensemble across label sets."""
from itertools import combinations
paths = list(Path('/kaggle/input').rglob('alignment.json'))
require(len(paths)==1,'Missing five run archive')
prior = json.loads(paths[0].read_text())
require(prior['stage']=='complete','Incomplete reference')
budgets = {1:5,2:10,5:1}
report = dict(primary='Upper arm recall versus five runs', tolerance_pp=2,
              calibration_choices=budgets, folds=[])
shape = (5,len(y))
methods = ['aligned','calibration']
hits = {m+str(k):np.zeros(shape,int) for k in budgets for m in methods}
prefix = {name:np.full(shape,-1) for name in hits}
seen = {k:np.zeros(shape,int) for k in budgets}
frozen = np.full(shape,-1)
# BUNDLE
    seed = i//6
    require((frozen[seed,va]==-1).all(),'Repeated fold')
    frozen[seed,va] = base
    for subject in np.unique(people[va]):
        local = np.flatnonzero(people[va]==subject)
        require(len(local)==48,'Incomplete subject')
        for k,nchoices in budgets.items():
            for selected in combinations(range(1,7),k):
                mask = np.isin(runs[va[local]],selected)
                cal,test = local[mask],local[~mask]
                require(len(cal)==8*k and not np.intersect1d(runs[va[cal]],runs[va[test]]).size,
                        'Test run in calibration')
                labels = y[va[cal]]
                require(np.array_equal(np.bincount(labels),[2*k]*4),'Calibration labels')
                personal = np.stack([v[cal[labels==c]].mean(0) for c in range(4)])
                aligned = rotate(personal,ref,wp)
                d = personal[2]-personal[3]
                d *= np.linalg.norm(w)/max(np.linalg.norm(d),1e-10)
                scores_by_method = {
                    'aligned':(patches(v[test])@aligned).sum(0).ravel()+bias,
                    'calibration':.9*margin[test]+.1*((v[test]-personal[2:].mean(0))@d)}
                idx = va[test]
                seen[k][seed,idx] += 1
                for method,m in scores_by_method.items():
                    require(np.isfinite(m).all(),'Nonfinite margin')
                    name = method+str(k)
                    p = np.where(base[test]>=2,np.where(m>=0,2,3),base[test])
                    if k==5:
                        expected = np.asarray(prior['predictions'][method][seed])[idx]
                        require(np.array_equal(p,expected),'Five run replay failed')
                    hits[name][seed,idx] += p==y[idx]
                    if selected==tuple(range(1,k+1)):
                        prefix[name][seed,idx] = p
            require((seen[k][seed,va[local]]==nchoices).all(),'Choice count mismatch')
    report['folds'].append(dict(split=sp['split'],candidate=fold['selected_candidate']))
    save(f'Validated {len(report["folds"])}/30')

# BUNDLE
require(np.array_equal(frozen,prior['predictions']['frozen']),'Frozen replay failed')
ids = np.unique(people)
require(len(ids)==62 and len(report['folds'])==30,'Incomplete evaluation')
draw = np.random.default_rng(20261212).integers(62,size=(20000,62))
def compare(a,b,mask):
    diff = a.astype(float)-b
    per = np.array([diff[:,mask&(people==s)].mean() for s in ids])
    return dict(delta=float(per.mean()),ci=np.quantile(per[draw].mean(1),[.025,.975]).tolist(),
                seeds=diff[:,mask].mean(1).tolist(), better=int((per>1e-9).sum()),
                worse=int((per< -1e-9).sum()))
def summarize(data,mask):
    out = {}
    for name,a in data.items():
        out[name] = dict(upper=float(a[:,mask&(y==3)].mean()),forearm=float(a[:,mask&(y==2)].mean()),
                         arms=float(a[:,mask&(y>=2)].mean()),overall=float(a[:,mask].mean()))
        for refname in ['frozen','aligned5','calibration'+name[-1]]:
            if name!=refname and refname in data:
                out[name]['vs_'+refname] = {label:compare(a,data[refname],mask&sel)
                    for label,sel in [('upper',y==3),('forearm',y==2),('arms',y>=2)]}
    return out
data = {'frozen':frozen==y}
for name,h in hits.items():
    k = int(name[-1])
    require((seen[k]==budgets[k]).all(),'Missing subset')
    require(np.array_equal(prefix[name]>=0,np.broadcast_to(runs>k,shape)),'Prefix split mismatch')
    data[name] = h/budgets[k]
summary = summarize(data,runs>=1)
for k in [1,2]:
    summary['aligned'+str(k)]['within_budget_tolerance'] = bool(
        summary['aligned'+str(k)]['vs_aligned5']['upper']['ci'][0]>=-.02)
report['summary'] = summary
chron = {'frozen':frozen==y}
chron.update({name:p==y for name,p in prefix.items()})
report['test_run6'] = summarize(chron,runs==6)
report['test_runs3_to_6'] = summarize({k:v for k,v in chron.items() if not k.endswith('5')},runs>=3)
report['correct_counts'] = {k:v.tolist() for k,v in hits.items()}
report['prefix_predictions'] = {k:v.tolist() for k,v in prefix.items()}
print({m:s['upper'] for m,s in summary.items()},flush=True)
save('complete')

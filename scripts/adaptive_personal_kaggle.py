"""Kaggle only. Inner validation exclusively on each designated calibration set."""
from collections import Counter
options = ['D','aligned','C','B','A','vote']
methods = options+['select','blend']
shape = (5,len(y))
hits = {m+str(k):np.zeros(shape,int) for k in budgets for m in methods}
prefix = {name:np.full(shape,-1) for name in hits}
seen = {k:np.zeros(shape,int) for k in budgets}
frozen = np.full(shape,-1)
vote = frozen.copy()
report = dict(primary='blend2 vs D2 arm accuracy',options=options,folds=[],choices=[])

def choose(inner,truth):
    # Balanced arm validation rows. Minimize squared margin error, with D as tie break.
    require(inner.shape==(len(options),len(truth)) and np.isfinite(inner).all(),'Invalid validation')
    loss = ((inner-truth)**2).mean(1)
    best = int(np.argmin(loss))
    # Prior mass of one half on D; evidence increases with calibration size.
    logw = -len(truth)*loss/2
    logw[0] += np.log(len(options)-1)
    weights = np.exp(logw-logw.max())
    return best,weights/weights.sum()

# BUNDLE
        local_runs = runs[va[local]]
        vote[seed,va[local]] = np.where(base[local]>=2,np.where(margin[local]>=0,2,3),base[local])
        cache = {}
        def fit(indices):
            key = tuple(indices)
            if key in cache:
                return cache[key]
            cal = local[indices]
            labels = y[va[cal]]
            n = len(cal)/8
            require(np.all(np.bincount(labels,minlength=4)==2*n),'Unbalanced calibration')
            personal = np.stack([v[cal[labels==c]].mean(0) for c in range(4)])
            aligned = rotate(personal,ref,wp)
            am = (patches(v[local])@aligned).sum(0).ravel()+bias
            arms = indices[labels>=2]
            z = v[local[arms]]
            target = np.where(labels[labels>=2]==2,1.,-1.)
            raw = margin[local]
            def adjust(a):
                return a-n/(n+1.)*a[arms].mean()
            b = raw+v[local]@corrected(z,target,raw[arms])
            d = am+v[local]@corrected(z,target,am[arms])
            # Cached margins are pointwise. Only calibration indices enter fitting.
            cache[key] = np.stack([adjust(d),am,adjust(b),b,adjust(raw),raw])
            return cache[key]

        for k,nchoices in budgets.items():
            for selected in combinations(range(1,7),k):
                cal = np.flatnonzero(np.isin(local_runs,selected))
                test = np.flatnonzero(~np.isin(local_runs,selected))
                require(len(cal)==8*k and len(test)==8*(6-k),'Split size')
                require(not np.intersect1d(local_runs[cal],local_runs[test]).size,'Outer overlap')
                if k==1:
                    by_time = sorted(cal,key=lambda j:records[va[local[j]]]['event_start'])
                    halves = [np.sort(by_time[:4]),np.sort(by_time[4:])]
                else:
                    halves = [cal[local_runs[cal]==run] for run in selected]
                inner,truth = [],[]
                for hold in halves:
                    train = np.setdiff1d(cal,hold)
                    require(not np.intersect1d(train,hold).size and
                            np.array_equal(np.union1d(train,hold),cal),'Inner overlap')
                    arms = hold[y[va[local[hold]]]>=2]
                    inner.append(fit(train)[:,arms])
                    truth.extend(np.where(y[va[local[arms]]]==2,1.,-1.))
                require(len(truth)==4*k,'Inner coverage')
                best,weights = choose(np.concatenate(inner,axis=1),np.array(truth))
                report['choices'].append([i,str(subject),list(selected),options[best],weights.tolist()])
                scores_test = fit(cal)[:,test]
                all_scores = np.vstack([scores_test,scores_test[best],weights@scores_test])
                require(np.isfinite(all_scores).all(),'Nonfinite margin')
                idx = va[local[test]]
                seen[k][seed,idx] += 1
                gate = base[local[test]]
                for method,m in zip(methods,all_scores):
                    name = method+str(k)
                    p = np.where(gate>=2,np.where(m>=0,2,3),gate)
                    hits[name][seed,idx] += p==y[idx]
                    if selected==tuple(range(1,k+1)):
                        prefix[name][seed,idx] = p
            require((seen[k][seed,va[local]]==nchoices).all(),'Choice count mismatch')
    report['folds'].append(dict(split=sp['split'],candidate=fold['selected_candidate']))
    save(f'Validated {len(report["folds"])}/30')
# BUNDLE
paths = list(Path('/kaggle/input').rglob('boundary.json'))
require(len(paths)==1,'Missing boundary comparator')
old = json.loads(paths[0].read_text())
require(old['stage']=='complete','Comparator incomplete')
data = {'frozen':frozen==y}
chron = dict(data)
for name,h in hits.items():
    k = int(name[-1])
    require(np.array_equal(prefix[name]>=0,np.broadcast_to(runs>k,shape)),'Prefix split')
    if name[:-1] in options[:-1]:
        require(np.array_equal(h,old['correct_counts'][name]) and
                np.array_equal(prefix[name],old['prefix_predictions'][name]),'Replay mismatch '+name)
    data[name] = h/budgets[k]
    chron[name] = prefix[name]==y

def summary(values,mask):
    out = {}
    for name,a in values.items():
        rec = dict(upper=float(a[:,mask&(y==3)].mean()),forearm=float(a[:,mask&(y==2)].mean()),
                   arms=float(a[:,mask&(y>=2)].mean()),overall=float(a[:,mask].mean()))
        if name.startswith(('select','blend')):
            for control in ['D'+name[-1],'aligned'+name[-1],'frozen']:
                rec['vs_'+control] = {label:compare(a,values[control],mask&sel)
                    for label,sel in [('upper',y==3),('forearm',y==2),('arms',y>=2)]}
        out[name]=rec
    return out
report['summary'] = summary(data,runs>=1)
report['test_run6'] = summary(chron,runs==6)
for k in (1,2):
    report[f'test_after_{k}'] = summary({n:v for n,v in chron.items() if n=='frozen' or n.endswith(str(k))},runs>k)
report['selection_counts'] = {k:dict(Counter(row[3] for row in report['choices'] if len(row[2])==k)) for k in budgets}
report['correct_counts'] = {k:v.tolist() for k,v in hits.items()}
report['prefix_predictions'] = {k:v.tolist() for k,v in prefix.items()}
print({m:s['arms'] for m,s in report['summary'].items()},flush=True)
save('complete')

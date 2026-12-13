"""Time weighting of the frozen personalized arm decision. Kaggle only."""
report = dict(primary='personal2 vs D2 arm accuracy',folds=[],budgets=budgets)
methods = ['D','personal','shared']
shape = (5,len(y))
hits = {m+str(k):np.zeros(shape,int) for k in budgets for m in methods}
prefix = {name:np.full(shape,-1) for name in hits}
seen = {k:np.zeros(shape,int) for k in budgets}
frozen = np.full(shape,-1)
vote = frozen.copy()
lag_scores = np.full((*shape,8),np.nan)

def sequences(inputs,key,grid_size,path_filter):
    data = np.empty((len(y),8,grid_size),np.float32)
    labs,rows = [],[]
    for p in _gather(inputs,path_filter):
        with np.load(p,allow_pickle=False) as f:
            r = json.loads(str(f['records_json']))
            a = preprocess_sequence(f[key].astype(np.float32),r)
            require(a.shape==(48,8,grid_size),'Invalid time axis')
            data[len(rows):len(rows)+len(r)] = a
            rows.extend(r)
            labs.extend(f['labels'])
    return data,np.array(labs),rows

def weights(profile,k):
    # Nonnegative evidence shrunk toward the original uniform rule.
    a = np.maximum(profile,0.)
    if a.sum()<1e-10:
        return np.full(8,1/8)
    return (k*a/a.sum()+np.full(8,2/8))/(k+2)

def unpatch(w):
    g = round(w.size**(1/3))//4
    return w.reshape(g,g,g,4,4,4).transpose(0,3,1,4,2,5).reshape(-1)

# BUNDLE
        if subject==np.unique(people[va])[0]:
            # Estimate population timing on training participants only.
            summary_profile = np.zeros(8)
            train_arm = tr[y[tr]>=2]
            for rows in np.array_split(train_arm,24):
                contrast = np.where(y[rows]==2,1.,-1.)
                summary_profile += ((seq[rows]@(w/sd))*contrast[:,None]).sum(0)
            summary_profile /= len(train_arm)
        waves = ((seq[va[local]]-mu)/sd).astype(float)
        source = waves@w+bias
        lag_scores[seed,va[local]] = source
        np.testing.assert_allclose(source.mean(1),margin[local],atol=2e-4)
# BUNDLE
                fixed = recenter(ac+z@delta_aligned,at+v[test]@delta_aligned)
                personal_profile = (source[np.searchsorted(local,arms)]*t[:,None]).mean(0)
                test_rows = np.searchsorted(local,test)
                vector = unpatch(aligned)+delta_aligned
                np.testing.assert_allclose(v[test]@vector+bias,at+v[test]@delta_aligned,atol=1e-6)
                # Preserve the original bias and calibration midpoint exactly.
                lagged = waves[test_rows]@vector
                lagged -= lagged.mean(1,keepdims=True)
                scores_by_method = dict(D=fixed,personal=fixed+lagged@weights(personal_profile,k),
                                        shared=fixed+lagged@weights(summary_profile,k))
                idx = va[test]
                seen[k][seed,idx] += 1
                for method,m in scores_by_method.items():
                    require(np.isfinite(m).all(),'Nonfinite timing')
                    name = method+str(k)
                    p = np.where(base[test]>=2,np.where(m>=0,2,3),base[test])
                    hits[name][seed,idx] += p==y[idx]
                    if selected==tuple(range(1,k+1)):
                        prefix[name][seed,idx] = p
            require((seen[k][seed,va[local]]==nchoices).all(),'Choice count mismatch')
    report['folds'].append(dict(split=sp['split'],candidate=fold['selected_candidate'],
                                source_profile=summary_profile.tolist()))
    save(f'Validated {len(report["folds"])}/30')
# BUNDLE
paths = list(Path('/kaggle/input').rglob('boundary.json'))
require(len(paths)==1,'Missing boundary reference')
reference = json.loads(paths[0].read_text())
require(reference['stage']=='complete','Incomplete comparator')
data,chron = {},{}
for name,h in hits.items():
    k = int(name[-1])
    require(np.array_equal(prefix[name]>=0,np.broadcast_to(runs>k,shape)),'Invalid prefix')
    if name.startswith('D'):
        require(np.array_equal(h,reference['correct_counts'][name]) and
                np.array_equal(prefix[name],reference['prefix_predictions'][name]),'Replay failed '+name)
    data[name] = h/budgets[k]
    chron[name] = prefix[name]==y

def summarize(values,mask):
    out = {}
    for name,a in values.items():
        rec = dict(upper=float(a[:,mask&(y==3)].mean()),forearm=float(a[:,mask&(y==2)].mean()),
                   arms=float(a[:,mask&(y>=2)].mean()),overall=float(a[:,mask].mean()))
        if name.startswith('personal'):
            for control in ['D'+name[-1],'shared'+name[-1]]:
                rec['vs_'+control] = {label:compare(a,values[control],mask&sel)
                    for label,sel in [('upper',y==3),('forearm',y==2),('arms',y>=2)]}
        out[name]=rec
    return out
report['summary'] = summarize(data,runs>=1)
report['test_run6'] = summarize(chron,runs==6)
for k in (1,2):
    report[f'test_after_{k}'] = summarize({n:v for n,v in chron.items() if n.endswith(str(k))},runs>k)
require(np.isfinite(lag_scores).all(),'Missing source scores')
signed = lag_scores.mean(0)*np.where(y==2,1.,-1.)[:,None]
profiles = np.array([[signed[(people==s)&(runs%2==parity)&(y>=2)].mean(0)
                      for s in ids] for parity in [1,0]])
def similarity(x):
    x = x-x.mean(-1,keepdims=True)
    return np.sum(np.prod(x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12),axis=0),axis=-1)
residual = similarity(profiles-profiles.mean(1,keepdims=True))
stable = (frozen==(y^1)).all(0)&(y>=2)
require(stable.sum()==139,'Persistent subset changed')
lookup = {(r['subject_id'],r['run_id'],r['event_start']):j for j,r in enumerate(records)}
previous = np.array([lookup.get((s,r,t-8),-1) for s,r,t in lookup])
report['timing'] = dict(seconds=list(range(6,21,2)),mean=profiles.mean((0,1)).tolist(),
    first=signed[(runs==1)&(y>=2)].mean(0).tolist(),later=signed[(runs>1)&(y>=2)].mean(0).tolist(),
    odd_even=float(similarity(profiles).mean()),residual=float(residual.mean()),
    residual_ci=np.quantile(residual[draw].mean(1),[.025,.975]).tolist(),
    peak_agreement=float((profiles[0].argmax(1)==profiles[1].argmax(1)).mean()),
    persistent=signed[stable].mean(0).tolist())
report['context'] = {}
for label,cond in [('leg',(previous>=0)&(y[previous]<2)),('arm',(previous>=0)&(y[previous]>=2)),
                   ('untracked',previous<0)]:
    mask = cond&(y>=2)
    report['context'][label]=dict(n=int(mask.sum()),persistent=int(stable[mask].sum()),
                                swap_rate=float((frozen[:,mask]==(y[mask]^1)).mean()) if mask.any() else None)
report['correct_counts'] = {k:v.tolist() for k,v in hits.items()}
report['prefix_predictions'] = {k:v.tolist() for k,v in prefix.items()}
print({m:s['arms'] for m,s in report['summary'].items()},flush=True)
save('complete')

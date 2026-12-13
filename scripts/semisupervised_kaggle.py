"""Fixed half blend of personal templates. No tuning on held out outcomes."""
budgets = {'A':(1,4,5),'B':(2,3,10),'C':(1,1,20),'D':(2,2,30)}
report = dict(primary='upper recall vs labeled5',tolerance_pp=2,weight=.5,
              labeled_unlabeled_choices=budgets,folds=[])
shape = (5,len(y))
decisions = {k:np.full((n,*shape),-1,dtype=np.int8) for k,(_,_,n) in budgets.items()}
prefix = {name:np.full(shape,-1,dtype=np.int8) for name in budgets}
frozen = np.full(shape,-1)
vote = frozen.copy()

def mixed(known,labels,unknown,score):
    # No true labels of the unlabeled or evaluation runs enter this function.
    trusted = np.stack([known[labels==c].mean(0) for c in range(4)])
    weights = np.exp(score-score.max(1,keepdims=True))
    weights /= weights.sum(1,keepdims=True)
    soft = (weights.T@unknown)/weights.sum(0)[:,None]
    return .5*(trusted+soft)
# BUNDLE
    seed = i//6
    require((frozen[seed,va]==-1).all(),'Repeated fold')
    frozen[seed,va] = base
    vote[seed,va] = np.where(base>=2,np.where(margin>=0,2,3),base)
    for subject in np.unique(people[va]):
        local = np.flatnonzero(people[va]==subject)
        require(len(local)==48,'Incomplete subject')
        run = runs[va[local]]
        for name,(l,u,n) in budgets.items():
            count = np.zeros(len(va),int)
            for known in combinations(range(1,7),l):
                labeled = np.isin(run,known)
                cal = local[labeled]
                labels = y[va[cal]]
                require(np.array_equal(np.bincount(labels),[2*l]*4),'Incomplete calibration')
                remaining = [j for j in range(1,7) if j not in known]
                for unknown in combinations(remaining,u):
                    pseudo = np.isin(run,unknown)
                    aux = local[pseudo]
                    test = local[~(labeled|pseudo)]
                    require(not (labeled&pseudo).any() and len(aux)==8*u and
                            len(test)==8*(6-l-u) and
                            not np.intersect1d(run[labeled|pseudo],runs[va[test]]).size,'Run overlap')
                    templates = mixed(v[cal],labels,v[aux],scores[aux])
                    chronological = known+unknown==tuple(range(1,l+u+1))
                    if chronological and not report['folds']:
                        other = mixed(v[cal],labels,v[aux[::-1]],scores[aux[::-1]])
                        np.testing.assert_allclose(templates,other,atol=1e-7)
                    aligned = rotate(templates,ref,wp)
                    a = (patches(v[test])@aligned).sum(0).ravel()+bias
                    require(np.isfinite(a).all(),'Invalid scores')
                    p = np.where(base[test]>=2,np.where(a>=0,2,3),base[test])
                    decisions[name][count[test],seed,va[test]] = p
                    if chronological:
                        prefix[name][seed,va[test]] = p
                    count[test]+=1
            require((count[local]==n).all(),'Missing combinations')
    report['folds'].append(dict(split=sp['split'],candidate=fold['selected_candidate']))
    save(f'Validated {len(report["folds"])}/30')
# BUNDLE
data = {'frozen':frozen==y}
chron = dict(data)
for k,n in [(1,5),(2,10),(5,1)]:
    key = 'aligned'+str(k)
    data['labeled'+str(k)] = np.asarray(eff['correct_counts'][key])/n
    chron['labeled'+str(k)] = np.asarray(eff['prefix_predictions'][key])==y
require(np.array_equal(data['labeled5'],np.asarray(prior['aligned'])==y),'Comparator mismatch')
for name,(l,u,n) in budgets.items():
    require((decisions[name]>=0).all() and np.all((decisions[name]>=2)==(frozen>=2)),'Gate changed')
    require(np.array_equal(prefix[name]>=0,np.broadcast_to(runs>l+u,shape)),'Prefix mismatch')
    data[name] = (decisions[name]==y).mean(0)
    chron[name] = prefix[name]==y

def summarize(values,mask):
    out = {}
    for name,a in values.items():
        rec = dict(upper=float(a[:,mask&(y==3)].mean()),forearm=float(a[:,mask&(y==2)].mean()),
                   arms=float(a[:,mask&(y>=2)].mean()),overall=float(a[:,mask].mean()))
        if name in budgets:
            for control in ['frozen','labeled1','labeled2','labeled5']:
                if control in values:
                    rec['vs_'+control] = {label:compare(a,values[control],mask&sel)
                        for label,sel in [('upper',y==3),('forearm',y==2),('arms',y>=2)]}
        out[name] = rec
    return out
report['summary'] = summarize(data,runs>=1)
report['test_run6'] = summarize(chron,runs==6)
report['test_runs3_to_6'] = summarize({k:chron[k] for k in ('frozen','labeled1','labeled2','C')},runs>=3)
report['test_runs5_to_6'] = summarize({k:chron[k] for k in ('frozen','labeled1','labeled2','C','D')},runs>=5)
report['within_tolerance'] = {k:report['summary'][k]['vs_labeled5']['upper']['ci'][0]>=-.02 for k in budgets}
report['decisions'] = {k:v.tolist() for k,v in decisions.items()}
report['prefix_predictions'] = {k:v.tolist() for k,v in prefix.items()}
print({m:s['upper'] for m,s in report['summary'].items()},flush=True)
save('complete')

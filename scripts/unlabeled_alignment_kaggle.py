"""Unlabeled target adaptation. Only training subjects supply movement labels."""
budgets = {2:10,5:1}
methods = ('covariance','pseudo')
report = dict(primary='covariance5 versus labeled5 upper recall', tolerance_pp=2,
              secondary='two runs, pseudo labels, chronological prefix',folds=[])
shape = (5,len(y))
# Store actual decisions by subset before any evaluation against held out labels.
decisions = {m+str(k):np.full((n,*shape),-1,dtype=np.int8)
             for k,n in budgets.items() for m in methods}
prefix = {name:np.full(shape,-1,dtype=np.int8) for name in decisions}
frozen = np.full(shape,-1)
vote = frozen.copy()

def covariance_maps(z,anchors):
    # Apply covariance to four fixed source anchors without forming voxel covariance.
    z = z-z.mean(0)
    return ((anchors@z.T)@z)/len(z)

def adapt(z,s,anchors,covref,ref,wp):
    # Inputs are restricted to calibration features and source model outputs.
    maps = covariance_maps(z,anchors)
    weights = np.exp(s-s.max(1,keepdims=True))
    weights /= weights.sum(1,keepdims=True)
    templates = (weights.T@z)/weights.sum(0)[:,None]
    return dict(covariance=rotate(maps,covref,wp),pseudo=rotate(templates,ref,wp))
# BUNDLE
    seed = i//6
    require((frozen[seed,va]==-1).all(),'Repeated fold')
    frozen[seed,va] = base
    vote[seed,va] = np.where(base>=2,np.where(margin>=0,2,3),base)
    anchors = ref-ref.mean(0)
    anchors /= np.linalg.norm(anchors,axis=1,keepdims=True)
    covref = covariance_maps(x,anchors)
    for subject in np.unique(people[va]):
        local = np.flatnonzero(people[va]==subject)
        require(len(local)==48,'Incomplete subject')
        for k,nchoices in budgets.items():
            count = np.zeros(len(va),int)
            for selected in combinations(range(1,7),k):
                mask = np.isin(runs[va[local]],selected)
                cal,test = local[mask],local[~mask]
                require(len(cal)==8*k and not np.intersect1d(runs[va[cal]],runs[va[test]]).size,
                        'Test run in alignment')
                transforms = adapt(v[cal],scores[cal],anchors,covref,ref,wp)
                if not report['folds'] and selected==tuple(range(1,k+1)):
                    reverse = adapt(v[cal[::-1]],scores[cal[::-1]],anchors,covref,ref,wp)
                    for m in methods:
                        np.testing.assert_allclose(transforms[m],reverse[m],atol=1e-7)
                target = patches(v[test])
                for method,aligned in transforms.items():
                    name = method+str(k)
                    a = (target@aligned).sum(0).ravel()+bias
                    require(np.isfinite(a).all(),'Invalid scores')
                    p = np.where(base[test]>=2,np.where(a>=0,2,3),base[test])
                    decisions[name][count[test],seed,va[test]] = p
                    if selected==tuple(range(1,k+1)):
                        prefix[name][seed,va[test]] = p
                count[test]+=1
            require((count[local]==nchoices).all(),'Missing subset')
    report['folds'].append(dict(split=sp['split'],candidate=fold['selected_candidate']))
    save(f'Validated {len(report["folds"])}/30')
# BUNDLE
ids = np.unique(people)
require(len(ids)==62 and len(report['folds'])==30,'Incomplete evaluation')
draw = np.random.default_rng(20261212).integers(62,size=(20000,62))
# Labeled target comparators are opened only after all predictions are final.
def archived(filename):
    paths = list(Path('/kaggle/input').rglob(filename))
    require(len(paths)==1,filename)
    result = json.loads(paths[0].read_text())
    require(result['stage']=='complete','Incomplete archive')
    return result
prior = archived('alignment.json')['predictions']
eff = archived('efficiency.json')
require(np.array_equal(frozen,prior['frozen']) and np.array_equal(vote,prior['arm_vote']),'Replay failed')
data = {'frozen':frozen==y,'vote':vote==y}
chron = dict(data)
for k,n in budgets.items():
    key = 'aligned'+str(k)
    data['labeled'+str(k)] = np.asarray(eff['correct_counts'][key])/n
    chron['labeled'+str(k)] = np.asarray(eff['prefix_predictions'][key])==y
    for method in methods:
        name = method+str(k)
        require((decisions[name]>=0).all(),'Missing decisions')
        require(np.all((decisions[name]>=2)==(frozen>=2)),'Gate changed')
        require(np.array_equal(prefix[name]>=0,np.broadcast_to(runs>k,shape)),'Prefix split mismatch')
        data[name] = (decisions[name]==y).mean(0)
        chron[name] = prefix[name]==y

def summarize(values,mask):
    out = {}
    for name,a in values.items():
        rec = dict(upper=float(a[:,mask&(y==3)].mean()),forearm=float(a[:,mask&(y==2)].mean()),
                   arms=float(a[:,mask&(y>=2)].mean()),overall=float(a[:,mask].mean()))
        if name.startswith(methods):
            for control in ['frozen','vote','labeled2','labeled5']:
                if control in values:
                    rec['vs_'+control] = {label:compare(a,values[control],mask&sel)
                        for label,sel in [('upper',y==3),('forearm',y==2),('arms',y>=2)]}
        out[name] = rec
    return out
report['summary'] = summarize(data,runs>=1)
report['run1'] = summarize(data,runs==1)
report['test_run6'] = summarize(chron,runs==6)
report['test_runs3_to_6'] = summarize({k:v for k,v in chron.items() if not k.endswith('5')},runs>=3)
report['within_tolerance'] = {name:report['summary'][name]['vs_labeled'+name[-1]]['upper']['ci'][0]>=-.02
                             for name in decisions}
report['decisions'] = {k:v.tolist() for k,v in decisions.items()}
report['prefix_predictions'] = {k:v.tolist() for k,v in prefix.items()}
print({m:s['upper'] for m,s in report['summary'].items()},flush=True)
save('complete')

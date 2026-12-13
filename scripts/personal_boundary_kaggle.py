"""Fixed correction rules for all budgets. Positive margin means forearm."""
report = dict(primary='D2 versus aligned2 upper recall',folds=[],budgets=budgets)
shape = (5,len(y))
methods = ['aligned','A','B','C','D']
hits = {m+str(k):np.zeros(shape,int) for k in budgets for m in methods}
prefix = {name:np.full(shape,-1) for name in hits}
seen = {k:np.zeros(shape,int) for k in budgets}
frozen = np.full(shape,-1)
vote = frozen.copy()

def corrected(z,t,vcal):
    # Fit a ridge update to signed margin residuals centered within calibration arms.
    # Calibration rows only determine the scale, coefficients and threshold.
    center = z.mean(0)
    z = z-center
    gram = z@z.T
    penalty = np.trace(gram)/len(z)
    require(penalty>0,'Degenerate arm calibration')
    residual = t-vcal
    residual -= residual.mean()
    alpha = np.linalg.solve(gram+penalty*np.eye(len(z)),residual)
    return z.T@alpha

# BUNDLE
                vote[seed,va[test]] = np.where(base[test]>=2,np.where(margin[test]>=0,2,3),base[test])
                arms = cal[labels>=2]
                z = v[arms]
                t = np.where(y[va[arms]]==2,1.,-1.)
                assert len(arms)==4*k and abs(t.sum())==0
                # Use identical input rows and penalty with either initial weight.
                am = (patches(v[local])@aligned).sum(0).ravel()+bias
                ac = am[np.searchsorted(local,arms)]
                at = am[np.searchsorted(local,test)]
                delta = corrected(z,t,margin[arms])
                delta_aligned = corrected(z,t,ac)
                shrink = k/(k+1.)
                def recenter(cal_margin,test_margin):
                    return test_margin-shrink*cal_margin.mean()
                b = margin[test]+v[test]@delta
                scores_by_method = {
                    'aligned':at,
                    'A':recenter(margin[arms],margin[test]),
                    'B':b,
                    'C':recenter(margin[arms]+z@delta,b),
                    'D':recenter(ac+z@delta_aligned,at+v[test]@delta_aligned)}
                idx = va[test]
                seen[k][seed,idx] += 1
                for method,m in scores_by_method.items():
                    require(np.isfinite(m).all(),'Nonfinite margin')
                    name = method+str(k)
                    p = np.where(base[test]>=2,np.where(m>=0,2,3),base[test])
                    hits[name][seed,idx] += p==y[idx]
                    if selected==tuple(range(1,k+1)):
                        prefix[name][seed,idx] = p
            require((seen[k][seed,va[local]]==nchoices).all(),'Choice count mismatch')
    report['folds'].append(dict(split=sp['split'],candidate=fold['selected_candidate']))
    save(f'Validated {len(report["folds"])}/30')

# BUNDLE
require(np.array_equal(vote,prior['predictions']['arm_vote']),'Arm vote mismatch')
paths = list(Path('/kaggle/input').rglob('efficiency.json'))
require(len(paths)==1,'Efficiency archive')
eff = json.loads(paths[0].read_text())
require(eff['stage']=='complete','Incomplete efficiency archive')
data = {'frozen':frozen==y,'vote':vote==y}
chron = dict(data)
for name,h in hits.items():
    k = int(name[-1])
    require((seen[k]==budgets[k]).all(),'Missing subset')
    require(np.array_equal(prefix[name]>=0,np.broadcast_to(runs>k,shape)),'Prefix mismatch')
    if name.startswith('aligned'):
        require(np.array_equal(h,eff['correct_counts'][name]) and
                np.array_equal(prefix[name],eff['prefix_predictions'][name]),'Alignment replay mismatch')
    data[name] = h/budgets[k]
    chron[name] = prefix[name]==y
for k,n in budgets.items():
    key = 'calibration'+str(k)
    data[key] = np.asarray(eff['correct_counts'][key])/n
    chron[key] = np.asarray(eff['prefix_predictions'][key])==y

def summary(values,mask):
    out = {}
    for name,a in values.items():
        rec = dict(upper=float(a[:,mask&(y==3)].mean()),forearm=float(a[:,mask&(y==2)].mean()),
                   arms=float(a[:,mask&(y>=2)].mean()),overall=float(a[:,mask].mean()))
        if name[0] in 'ABCD':
            for control in ['frozen','vote','aligned'+name[-1],'calibration'+name[-1]]:
                rec['vs_'+control] = {label:compare(a,values[control],mask&sel)
                    for label,sel in [('upper',y==3),('forearm',y==2),('arms',y>=2)]}
        out[name] = rec
    return out

report['summary'] = summary(data,runs>=1)
report['test_run6'] = summary(chron,runs==6)
report['test_runs3_to_6'] = summary({k:v for k,v in chron.items() if not k.endswith('5')},runs>=3)
report['test_runs2_to_6'] = summary({k:v for k,v in chron.items() if k.endswith('1') or k in ['frozen','vote']},runs>=2)
report['correct_counts'] = {k:v.tolist() for k,v in hits.items()}
report['prefix_predictions'] = {k:v.tolist() for k,v in prefix.items()}
print({m:s['upper'] for m,s in report['summary'].items()},flush=True)
save('complete')

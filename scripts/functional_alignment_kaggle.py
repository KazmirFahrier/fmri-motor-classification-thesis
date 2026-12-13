"""Inserted by build_functional_alignment.py. All numeric work runs on Kaggle."""
methods = ['frozen','arm_vote','calibration','aligned']
pred = {m:np.full((5,len(y)),-1) for m in methods}
report = dict(primary='aligned minus frozen upper arm recall', calibration_runs=5,
              patch_side=4, identity_penalty=1., folds=[])

def patches(x):
    g = round(x.shape[1]**(1/3))
    n = g//4
    return x.reshape(len(x),n,4,n,4,n,4).transpose(1,3,5,0,2,4,6).reshape(n**3,len(x),64)

def rotate(person,reference,weight):
    # Solve min ||A R - B||^2 + ||R - I||^2 with R orthogonal per patch.
    # Only the span of the eight local templates needs to rotate.
    def normalize(z):
        a = patches(z-z.mean(0))
        return a/np.maximum(np.linalg.norm(a,axis=(1,2),keepdims=True),1e-10)
    a,b = normalize(person),normalize(reference)
    q,_ = np.linalg.qr(np.concatenate([a,b],axis=1).transpose(0,2,1))
    aq,bq = a@q,b@q
    u,_,vt = np.linalg.svd(aq.transpose(0,2,1)@bq+np.eye(8))
    r = u@vt
    change = q@((r-np.eye(8))@(q.transpose(0,2,1)@weight))
    aligned = weight+change
    np.testing.assert_allclose(np.linalg.norm(aligned),np.linalg.norm(weight),rtol=1e-7)
    require(np.linalg.norm(aq@r-bq)<=np.linalg.norm(aq-bq)+1e-7,'Alignment objective failed')
    return aligned

def evaluate(i,block):
    fold = archive['folds'][i]
    sp = splits[i]
    tr,va = sp['train_idx'],sp['val_idx']
    check_split(records,tr,va)
    require(sp['split']==fold['split'] and tr.tolist()==fold['train_idx'] and
            va.tolist()==fold['val_idx'],'Split changed')
    mu,sd = standardize(block,tr)
    x = ((block[tr]-mu)/sd).astype(float)
    v = ((block[va]-mu)/sd).astype(float)
    model = SVC(C=1e-4,kernel='precomputed',decision_function_shape='ovr',random_state=0)
    model.fit(x@x.T,y[tr])
    kernel = v@x.T
    scores = model.decision_function(kernel)
    base = scores.argmax(1)
    require(base.tolist()==fold['independent'] and
            np.allclose(scores,fold['decision_scores'],rtol=0,atol=1e-5),'Replay failed')
    # Recover the frozen forearm vs upper arm hyperplane, checked against sklearn.
    model.decision_function_shape='ovo'
    margin = model.decision_function(kernel)[:,-1]
    sv = model.support_
    first = int(model.n_support_[:2].sum())
    middle = first+model.n_support_[2]
    coef = np.r_[model.dual_coef_[2,first:middle],model.dual_coef_[2,middle:]]
    w = coef@x[sv[first:]]
    bias = model.intercept_[-1]
    np.testing.assert_allclose(v@w+bias,margin,atol=1e-6)
    require(np.array_equal(model.classes_,np.arange(4)),'Class order changed')
    ref = np.stack([x[y[tr]==c].mean(0) for c in range(4)])
    wp = patches(w[None,:]).transpose(0,2,1)
    if not report['folds']:
        np.testing.assert_allclose(rotate(ref,ref,wp),wp,atol=1e-7)
        np.testing.assert_allclose((patches(v[:8])@wp).sum(0).ravel()+bias,margin[:8],atol=1e-6)
    result = dict(arm_vote=margin,aligned=np.full(len(va),np.nan),calibration=np.full(len(va),np.nan))
    seen = np.zeros(len(va),int)
    for subject in np.unique(people[va]):
        local = np.flatnonzero(people[va]==subject)
        for run in range(1,7):
            test = local[runs[va[local]]==run]
            cal = local[runs[va[local]]!=run]
            require(len(test)==8 and len(cal)==40 and not np.intersect1d(cal,test).size,
                    'Personal split mismatch')
            labels = y[va[cal]]
            require(np.array_equal(np.bincount(labels),[10]*4),'Incomplete calibration')
            personal = np.stack([v[cal[labels==c]].mean(0) for c in range(4)])
            aligned = rotate(personal,ref,wp)
            result['aligned'][test] = (patches(v[test])@aligned).sum(0).ravel()+bias
            # Simple labeled control: 10 percent personal arm direction at matched norm.
            d = personal[2]-personal[3]
            d *= np.linalg.norm(w)/max(np.linalg.norm(d),1e-10)
            result['calibration'][test] = .9*margin[test]+.1*((v[test]-personal[2:].mean(0))@d)
            seen[test]+=1
    require((seen==1).all() and (pred['frozen'][i//6,va]==-1).all(),'Duplicate evaluation')
    pred['frozen'][i//6,va] = base
    out = dict(split=sp['split'],candidate=fold['selected_candidate'],idx=va.tolist())
    for name,m in result.items():
        require(np.isfinite(m).all(),'Invalid margin')
        pred[name][i//6,va] = np.where(base>=2,np.where(m>=0,2,3),base)
        out[name] = m.tolist()
    report['folds'].append(out)
    save(f'Validated {len(report["folds"])}/30')

# INSERT FROZEN LOOP
for name,p in pred.items():
    summary[name]['upper'] = contrast(p,base,y==3)
    summary[name]['forearm'] = contrast(p,base,y==2)
    summary[name]['upper_first'] = contrast(p,base,(y==3)&(runs==1))
    summary[name]['upper_later'] = contrast(p,base,(y==3)&(runs!=1))
for control in ['arm_vote','calibration']:
    summary['aligned_vs_'+control] = {key:contrast(pred['aligned'],pred[control],mask)
        for key,mask in [('arms',arm),('upper',y==3),('forearm',y==2)]}

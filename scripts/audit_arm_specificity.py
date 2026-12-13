"""Participant held out spatial diagnostics on the preselected matched scans."""
import json
import sys
import hashlib
from pathlib import Path
import nibabel as nib
import numpy as np
from audit_arm_errors import verified_events

def associations(rows,scores,index):
    data,_,_,keys,order,_,_,_ = verified_events(Path(sys.argv[2]),Path(sys.argv[3]))
    margins = np.full((5,len(keys)),np.nan)
    for n,f in enumerate(data['folds']):
        y = np.array(f['decision_scores'])
        margins[n//6,np.array(order)[f['val_idx']]] = y[:,2]-y[:,3]
    lookup = dict(zip(keys,margins.mean(0)))
    i,c,a,b = index(rows)
    y,people = [],[]
    for key,e,f in rows:
        s,r = key.split('_')[0],int(key[-2:])
        people.append(s)
        y.append((lookup[s,r,e['tr']]-lookup[s,r,f['tr']])*(1 if e['label']==2 else -1))
    columns = [np.ones(len(y))]
    for region in ['sensor','visual','other']:
        v = scores[region]['evidence']
        columns.append(v[i,c,a]-v[i,c,b])
    columns.append([e['first']-f['first'] for _,e,f in rows])
    columns.append(y)
    z = np.array(columns).T
    groups = [z[np.array(people)==s] for s in sorted(set(people))]
    gram = np.array([g.T@g/len(g) for g in groups])
    draws = np.random.default_rng(20261212).multinomial(40,np.ones(40)/40,size=20000)
    def fit(g):
        return (np.linalg.pinv(g[...,:-1,:-1])@g[...,:-1,-1:])[...,1:4,0]
    boot = fit((draws@gram.reshape(40,-1)).reshape(-1,6,6))
    return np.round(np.vstack([fit(gram.sum(0)),np.quantile(boot,[.025,.975],axis=0)]).T,5).tolist()

def center(x):
    return x-x.mean(-1,keepdims=True)

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def summary(values,ids):
    x = np.array([values[ids==s].mean(0) for s in np.unique(ids)])
    boot = np.random.default_rng(20261212).integers(len(x),size=(20000,len(x)))
    d = x[:,0]-x[:,1]
    return np.round([*x.mean(0),d.mean(),*np.quantile(d[boot].mean(1),[.025,.975]),
                     (values[:,0]>values[:,1]).sum()],6).tolist()

def interaction(values,ids,first):
    dif = values[:,0]-values[:,1]
    blocks = np.array([[dif[(ids==s)&which].mean() if ((ids==s)&which).any() else np.nan
                        for which in (first,~first)] for s in np.unique(ids)])
    def contrast(x):
        means = np.nanmean(x,axis=-2)
        return means[...,0]-means[...,1]
    draws = np.random.default_rng(20261212).integers(len(blocks),size=(20000,len(blocks)))
    paired = blocks[np.isfinite(blocks).all(1)]
    return dict(first_minus_later=[float(contrast(blocks)),*np.quantile(contrast(blocks[draws]),[.025,.975])],
                paired_people=len(paired),paired=summary(paired,np.arange(len(paired))))

def score(x,ids):
    # dimensions run, movement, occurrence, half, voxel
    x = center(x.astype(float))
    coherence = np.prod(unit(x),axis=3).sum(-1)
    m = x.mean(3)
    templates = np.array([m[ids==s].mean((0,2)) for s in np.unique(ids)])
    idx = np.searchsorted(np.unique(ids),ids)
    held = (templates.sum(0)-templates[idx])/(len(templates)-1)
    direction = unit(held[:,2]-held[:,3])
    leg = unit(held[:,0]-held[:,1])
    shared = unit(held[:,2:].mean(1)-held[:,:2].mean(1))
    independent = unit(direction-(direction*shared).sum(-1,keepdims=True)*shared)
    def project(maps,axis):
        return (maps*axis[:,None,None,:]).sum(-1)
    signs = np.array([1.,-1.])[None,:,None]
    arms = m[:,2:]
    # Decompose the original half correlation using the held out spatial axis.
    halves = unit(x[:,2:])
    axial = (halves*direction[:,None,None,None,:]).sum(-1).prod(-1)
    off_axis = halves - (halves*direction[:,None,None,None,:]).sum(-1,keepdims=True)*direction[:,None,None,None,:]
    remainder = (off_axis[:,:,:,0]*off_axis[:,:,:,1]).sum(-1)
    np.testing.assert_allclose(axial+remainder,coherence[:,2:],atol=1e-9)
    personal = np.zeros_like(direction)
    for j,s in enumerate(ids):
        others = (ids==s)&(np.arange(len(ids))!=j)
        if others.any():
            ref = arms[others].mean((0,2))
            personal[j] = unit(ref[0]-ref[1])
    return dict(coherence=coherence[:,2:],strength=np.sqrt((arms**2).mean(-1)),
                axial=axial,remainder=remainder,
                personal=project(unit(arms),personal)*signs,
                evidence=project(unit(arms),direction)*signs,
                projection=project(arms,direction)*signs,
                residual=project(unit(arms),independent)*signs,
                shared=project(unit(arms),shared),
                legs=project(unit(m[:,:2]),leg)*signs)

def main(root):
    atlas = root/'res-02_atlas-HOCPA_desc-th25_dseg.nii.gz'
    t1 = root/'res-02_desc-brain_T1w.nii.gz'
    if not np.allclose(nib.load(atlas).affine,nib.load(t1).affine):
        raise ValueError('Atlas grid mismatch')
    labels = np.asarray(nib.load(atlas).dataobj)[::2,::2,::2].ravel()
    base = json.loads((root/'audit.json').read_text())['sha256']
    pairs = json.loads((root/'paired_events.json').read_text())
    keys = sorted(base)
    ids = np.array([k.split('_')[0] for k in keys])
    maps,coverage,dice = [],[],[]
    for key in keys:
        with np.load(root/(key+'.aligned.npz')) as r:
            if str(r['source'])!=base[key] or np.linalg.det(r['tx'][:9].reshape(3,3))<=0:
                raise ValueError(key)
            maps.append(r['maps'])
            coverage.append(r['coverage'])
            dice.append(float(r['dice']))
    maps = np.stack(maps)
    coverage = np.array(coverage)
    sensor = np.isin(labels,[7,17,26])
    visual = np.isin(labels,[22,23,24,32,36,47,48])
    masks = dict(sensor=sensor,visual=visual,other=(labels>0)&~sensor&~visual,cortex=labels>0)
    result = dict(dice=[min(dice),float(np.median(dice)),max(dice)],
                  references={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              [atlas,t1,root/'atlas-HOCPA_dseg.tsv',root/'paired_events.json']})
    def index(rows):
        return np.array([(keys.index(k),a['label']-2,1-a['first'],1-b['first']) for k,a,b in rows]).T
    i,c,a,b = index(pairs['discordant'])
    if len(i)!=67 or len(set(ids[i]))!=40 or (a==b).any():
        raise ValueError('Pair mismatch')
    scores = {}
    for name,mask in masks.items():
        valid = mask & (coverage.mean(0)>=.90)
        z = score(maps[...,valid],ids)
        scores[name] = z
        report = dict(voxels=int(valid.sum()),min_coverage=float(coverage[:,valid].mean(1).min()))
        for metric,v in z.items():
            if not np.isfinite(v).all():
                raise ValueError(metric)
            if metric=='legs':
                report['leg_positive_fraction'] = float((v>0).mean())
                continue
            values = np.column_stack([v[i,c,a],v[i,c,b]])
            if metric=='personal':
                eligible = np.array([(ids==s).sum()>1 for s in ids[i]])
                report['personal_n'] = [int(eligible.sum()),len(set(ids[i][eligible]))]
                report[metric] = summary(values[eligible],ids[i][eligible])
                report['group_same_subset'] = summary(np.column_stack([
                    z['evidence'][i,c,a],z['evidence'][i,c,b]])[eligible],ids[i][eligible])
                continue
            report[metric] = summary(values,ids[i])
            if metric=='evidence':
                report['interaction']=interaction(values,ids[i],np.array([keys[j].endswith('01') for j in i]))
                report['positive_counts'] = (values>0).sum(0).tolist()
                for group,select in dict(run1=np.array([keys[j].endswith('01') for j in i]),
                                          forearm=c==0,upper=c==1,later=np.array([not keys[j].endswith('01') for j in i]),
                                          high_coverage=coverage[i][:,valid].mean(1)>=.9).items():
                    if select.any():
                        report[group]=summary(values[select],ids[i][select])
                j,h,u,w = index(pairs['controls'])
                report['controls']=summary(np.column_stack([v[j,h,u],v[j,h,w]]),ids[j])
        result[name]=report
    for metric in ['evidence','coherence']:
        v = scores['sensor'][metric]-scores['visual'][metric]
        result['sensor_minus_visual_'+metric]=summary(np.column_stack([v[i,c,a],v[i,c,b]]),ids[i])
    result['margin_slopes'] = associations(pairs['discordant'],scores,index)
    (root/'specificity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['dice'])

if __name__=='__main__':
    main(Path(sys.argv[1]))

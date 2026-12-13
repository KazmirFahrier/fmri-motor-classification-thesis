"""Descriptive paired, participant weighted analysis. No decoder changes."""
from pathlib import Path
import sys
import numpy as np
import json
from collections import defaultdict

def summarize(pairs):
    people = defaultdict(list)
    for key, a, b in pairs:
        people[key.split('_')[0]].append((a,b))
    out = dict(pairs=len(pairs),people=len(people))
    draws = np.random.default_rng(20261212).integers(len(people),size=(20000,len(people)))
    for metric in ['fd','peak_fd','delayed_fd','dvars','strength','coherence','opposite','mirror','rest','first']:
        x = np.array([np.mean([[a[metric],b[metric]] for a,b in rows],axis=0) for rows in people.values()])
        d = x[:,0]-x[:,1]
        out[metric] = np.round([*x.mean(0),d.mean(),*np.quantile(d[draws].mean(1),[.025,.975]),
                               np.median(d),sum(a[metric]>b[metric] for _,a,b in pairs)],6).tolist()
    return out

def adjusted(pairs):
    # Each participant has total weight one. Resample whole participant blocks.
    blocks = defaultdict(list)
    for key,a,b in pairs:
        blocks[key.split('_')[0]].append([1]+[a[m]-b[m] for m in
            ['first','rest','fd','delayed_fd','dvars','coherence']])
    gram = np.array([np.array(x).T@x/len(x) for x in blocks.values()])
    draws = np.random.default_rng(20261212).multinomial(40,np.ones(40)/40,size=20000)
    def intercept(g):
        return (np.linalg.pinv(g[...,:-1,:-1])@g[...,:-1,-1:])[...,0,0]
    sims = intercept((draws@gram.reshape(40,-1)).reshape(-1,7,7))
    return [float(intercept(gram.sum(0))),*np.quantile(sims,[.025,.975])]

def audit(root):
    runs = json.loads((root/'runs.json').read_text())
    discordant, controls, checks, correlations = [],[],[],[]
    hashes = {}
    for key,expected in runs.items():
        data = json.loads((root/(key+'.motion.json')).read_text())
        hashes[key] = data['sha256']
        checks.append(data['synthetic_error'])
        correlations.append(np.corrcoef(data['fd'][1:],data['dvars'][1:])[0,1])
        for e,base in zip(data['events'],expected,strict=True):
            if not base.items() <= e.items():
                raise ValueError(key)
            e['rest'] = int(e['before']=='Rest')
            e['first'] = int(e['tr']<112)
        for i in [0,2]:
            a,b = data['events'][i:i+2]
            if not np.isclose(a['mirror'],b['mirror']):
                raise ValueError('Asymmetric pair correlation')
            b['mirror'] = a['mirror']
            if a['correct'] and b['correct']:
                controls.append((key,a,b))
            if b['swapped']:
                a,b = b,a
            if a['swapped'] and b['correct']:
                discordant.append((key,a,b))
    if (len(discordant),len(controls),len(set(hashes.values())))!=(67,36,62):
        raise ValueError('Incomplete or duplicate images')
    result = dict(adjusted_coherence=adjusted(discordant),sha256=hashes,synthetic_max_abs=np.max(np.abs(checks),axis=0).tolist(),
                  median_fd_dvars_correlation=np.median(correlations),
                  discordant=summarize(discordant),controls=summarize(controls))
    for name,fn in [('early',lambda k,a,b:a['first']),('late',lambda k,a,b:b['first']),
                    ('qc_sensitivity',lambda k,a,b:k.split('_')[0] not in ('sub-42','sub-52')),
                    ('run1',lambda k,a,b:k.endswith('01')),('later',lambda k,a,b:not k.endswith('01')),
                    ('no_rest',lambda k,a,b:not (a['rest'] or b['rest'])),
                    ('forearm',lambda k,a,b:a['label']==2),('upper',lambda k,a,b:a['label']==3)]:
        result[name]=summarize([row for row in discordant if fn(*row)])
    (root/'paired_events.json').write_text(json.dumps(dict(discordant=discordant,controls=controls),indent=2))
    (root/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=='__main__':
    result=audit(Path(sys.argv[1]))
    for name in ['discordant','controls','synthetic_max_abs','median_fd_dvars_correlation']:
        print(name,result[name])

"""Kaggle only. Exploratory spatial correspondence, no classifier fitting."""
from scipy.stats import rankdata
from itertools import combinations

def archived(name):
    paths = list(Path('/kaggle/input').rglob(name))
    require(len(paths)==1,name)
    d = json.loads(paths[0].read_text())
    require(d['stage']=='complete',name)
    return d

reg = archived('regional.json')['registration']
align = archived('alignment.json')['predictions']
ids = np.unique(people)
require(len(ids)==62 and set(ids)==set(reg),'Subjects')
pred = np.full((5,len(y)),-1)
for j,f in enumerate(archive['folds']):
    sp = splits[j]
    check_split(records,sp['train_idx'],sp['val_idx'])
    require(f['val_idx']==sp['val_idx'].tolist(),'Fold mismatch')
    pred[j//6,f['val_idx']] = f['independent']
require(np.array_equal(pred,align['frozen']) and (pred>=0).all(),'Frozen replay')
ix = np.array([[[np.flatnonzero((people==s)&(runs==r)&(y==c)) for c in range(4)]
                for r in range(1,7)] for s in ids])
require(ix.shape==(62,6,4,2),'Design')
stable = (pred==(y^1)).all(0)
errors = stable[ix[:,:,2:]].sum((2,3))
require(errors.sum()==139 and (errors.sum(1)>0).sum()==47,'Persistent errors')
gain = ((np.asarray(align['aligned'])==y).astype(float)-(pred==y)).mean(0)[ix[:,:,2:]].mean((2,3))
dice = np.array([reg[s]['dice'] for s in ids])
atlas = reference('res-02_atlas-HOCPA_desc-th25_dseg.nii.gz','b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41')
labels = sitk.GetArrayFromImage(atlas).T
region = np.isin(labels,[7,17,26,22,23,24,32,36,47,48])
coords = np.argwhere(region)[::2]
sensor = np.isin(labels[tuple(coords.T)],[7,17,26])
physical = (np.array(atlas.GetDirection()).reshape(3,3)@(coords*atlas.GetSpacing()).T).T+atlas.GetOrigin()
# Reference physical coordinates are LPS, as are the archived fixed to moving transforms.
def grid(s):
    h = volume(s,True)
    affine = np.diag([-1.,-1.,1.,1.])@h.get_best_affine()
    t = reg[s]
    a = np.asarray(t['transform'][:9]).reshape(3,3)
    b = np.asarray(t['transform'][9:])
    c = np.asarray(t['center'])
    world = (physical-c)@a.T+c+b
    native = (world-affine[:3,3])@np.linalg.inv(affine[:3,:3]).T
    return (native*31/(np.array(h.get_data_shape()[:3])-1)).T
grids = []
for s in ids:
    grids.append(grid(s))
    print('Geometry',s,flush=True)
valid = np.all((np.array(grids)>=0)&(np.array(grids)<=31),axis=(0,1))
require(valid[sensor].mean()>.9 and valid[~sensor].mean()>.9,'Field of view')
block,targets,recs = load_and_preprocess([], 'sigma1p4_offset_3_length_8_sequence',32**3,'ns32')
require(records==recs and np.array_equal(y,targets),'Input mismatch')
# Average only within run and class. Contrast before interpolation.
maps = []
for j,g in enumerate(grids):
    m = block[ix[j]].mean(2)
    contrasts = np.stack([m[:,2]-m[:,3],m[:,0]-m[:,1]])
    maps.append([[map_coordinates(v.reshape(32,32,32),g,order=1) for v in pair] for pair in contrasts])
maps = np.asarray(maps,dtype=float)
require(np.isfinite(maps).all(),'Missing voxels')
draws = np.random.default_rng(20261213).integers(62,size=(10000,62))
def unit(z):
    z = z-z.mean(-1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-10)
def corr(x,y):
    return (unit(x)*unit(y)).sum(-1)
def association(x,y):
    # Two split correlations averaged, resampling participants jointly across splits.
    def rho(a,b):
        return corr(rankdata(a,axis=-1),rankdata(b,axis=-1))
    both = rho(x,y)
    bs = np.mean([rho(a[draws],b[draws]) for a,b in zip(x,y)],axis=0)
    return dict(rho=float(both.mean()),splits=both.tolist(),ci=np.quantile(bs,[.025,.975]).tolist())
def adjusted(x,y,reliability,strength):
    def fit(idx):
        z = np.stack([x[:,idx],reliability[:,idx],strength[:,idx],
                      np.broadcast_to(dice[idx],x[:,idx].shape)],axis=-1)
        z = (z-z.mean(-2,keepdims=True))/np.maximum(z.std(-2,keepdims=True),1e-10)
        return (np.linalg.pinv(z)@y[:,idx,...][...,None])[...,0,0].mean(0)
    return dict(errors_per_sd=float(fit(np.arange(62))),ci=np.quantile(fit(draws),[.025,.975]).tolist())
def location(avg,group,xyz):
    distances = []
    for side in [-1,1]:
        mask = xyz[:,0]*side>0
        for sign in [-1,1]:
            def peak(x):
                a = sign*x[:,mask]
                n = max(1,a.shape[1]//10)
                return xyz[mask][np.argpartition(a,-n,axis=1)[:,-n:]].mean(1)
            distances.append(np.linalg.norm(peak(avg)-peak(group),axis=1))
    return np.mean(distances,axis=0)

def analyze(z,xyz):
    results = defaultdict(list)
    for split in [0,1]:
        src = np.arange(6)%2==split
        train = z[:,src]
        avg = train.mean(1)
        group = (avg.sum(0)-avg)/61
        results['mismatch'].append(1-corr(avg,group))
        results['distance'].append(location(avg,group,xyz))
        results['repeat'].append(np.mean([corr(train[:,i],train[:,j]) for i,j in combinations(range(3),2)],0))
        results['strength'].append(avg.std(1))
        results['errors'].append(errors[:,~src].sum(1))
        results['upper'].append(stable[ix[:,~src,3]].sum((1,2)))
        results['forearm'].append(stable[ix[:,~src,2]].sum((1,2)))
        results['gain'].append(gain[:,~src].mean(1))
    d = {k:np.stack(v) for k,v in results.items()}
    out = {k:association(d['mismatch'],d[k]) for k in ['errors','upper','forearm','gain']}
    out['adjusted'] = adjusted(d['mismatch'],d['errors'],d['repeat'],d['strength'])
    out['distance_errors'] = association(d['distance'],d['errors'])
    out['median_distance_mm'] = float(np.median(d['distance']))
    out['reliability_errors'] = association(d['repeat'],d['errors'])
    out['median_repeat'] = float(np.median(d['repeat']))
    out['median_group_similarity'] = float(1-np.median(d['mismatch']))
    out['mismatch_consistency'] = float(corr(*rankdata(d['mismatch'],axis=1)))
    return out,d
report = dict(participants=62,errors=int(errors.sum()),sensor_voxels=int((sensor&valid).sum()),
              visual_voxels=int((~sensor&valid).sum()),stage='complete')
for name,z in [('sensor_arm',maps[:,0][:,:,sensor&valid]),('visual_arm',maps[:,0][:,:,~sensor&valid]),
               ('sensor_leg',maps[:,1][:,:,sensor&valid])]:
    require(z.shape[:2]==(62,6),'Map order')
    report[name],d = analyze(z,physical[valid & (~sensor if name=='visual_arm' else sensor)])
    np.savez_compressed(work/(name+'.npz'),subjects=ids,dice=dice,**d)
    print(name,report[name],flush=True)
(work/'correspondence.json').write_text(json.dumps(report,indent=2,allow_nan=False))

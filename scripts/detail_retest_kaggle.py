"""Session one training, session two testing. No event order inputs."""
from scipy.ndimage import map_coordinates
assert len(a)==10 and len(jobs)==20
results=[]
hashes=[]
def sample(scan,coords):
    x,shape,aff,tr,events,lab,digest=scan
    nt=x.shape[1]
    frame=(events.onset.to_numpy()[:,None]+np.arange(6,22,2))/tr
    assert frame.max()<=nt-1 and frame.min()>=0
    n=frame.astype(int)
    z=x[:,n]*(1-(frame-n))+x[:,np.minimum(n+1,nt-1)]*(frame-n)
    dims=tuple((np.array(shape)+2)//3)
    data=z.reshape(*dims,-1)
    return np.stack([map_coordinates(v,coords,order=1) for v in np.moveaxis(data,-1,0)]).reshape(15,8,-1)

def kernel_views(z,mask):
    x=z[:,:,mask.ravel()]
    x=(x-x.mean((0,1)))/np.maximum(x.std((0,1)),1e-5)
    # Compare coarse spatial pooling with values before pooling.
    avg=x.mean(1)
    ids=np.full(mask.size,-1)
    ids[mask.ravel()]=np.arange(mask.sum())
    grid=ids.reshape(mask.shape)
    edges=[]
    for axis in range(3):
        q=np.moveaxis(grid,axis,0)
        i,j=q[:-1],q[1:]
        valid=(i>=0)&(j>=0)
        edges.append(avg[:,i[valid]]-avg[:,j[valid]])
    cells=np.indices(mask.shape).reshape(3,-1)[:,mask.ravel()]//3
    parcels=np.unique(cells.T,axis=0,return_inverse=True)[1].ravel()
    coarse=np.stack([x[:,:,parcels==k].mean(2) for k in range(parcels.max()+1)],axis=2)
    return dict(pooled=coarse.mean(1),curve=coarse,map=avg,time_map=x,
                gradient=np.concatenate(edges,axis=1))

for i in range(10):
    train,test=[extract((j,jobs[j])) for j in [2*i,2*i+1]]
    hashes.extend([train[-1],test[-1]])
    dims=tuple((np.array(train[1])+2)//3)
    coords=np.indices(dims).reshape(3,-1).astype(float)
    target=nib.affines.apply_affine(np.linalg.inv(test[2])@train[2],coords.T*3).T/3
    raw=train[0]
    mask=((raw.mean(1)>.25*np.percentile(raw.mean(1),99))&(raw.std(1)>0)).reshape(dims)
    assert mask.sum()>50
    z1=sample(train,coords)
    z2=sample(test,target)
    assert np.isfinite(z1).all() and np.isfinite(z2).all()
    A,B=kernel_views(z1,mask),kernel_views(z2,mask)
    labels,truth=train[5],test[5]
    assert len(labels)==len(truth)==15
    classes=np.array(sorted(set(labels)))
    scores=dict(order=float((labels==truth).mean()))
    for key in A:
        x=A[key].reshape(15,-1)
        v=B[key].reshape(15,-1)
        mu=x.mean(0)
        x=x-mu
        gram=x@x.T
        alpha=np.linalg.solve(gram+np.eye(15)*np.trace(gram)/15,
                              (labels[:,None]==classes).astype(float)-1/3)
        prediction=classes[((v-mu)@x.T@alpha).argmax(1)]
        scores[key]=float((prediction==truth).mean())
    results.append(scores)
    print("verified sessions",i+1,flush=True)
w=np.random.default_rng(20261215).multinomial(10,np.ones(10)/10,size=20000)/10
def summary(z):
    return dict(mean=float(z.mean()),ci=np.quantile(w@z,[.025,.975]).tolist())
accuracy={key:np.array([r[key] for r in results]) for key in results[0]}
report=dict(n=10,events=150,digest=hashlib.sha256("".join(hashes).encode()).hexdigest(),
            scores={k:dict(accuracy=summary(z),vs_pooled=summary(z-accuracy["pooled"]),
                           vs_map=summary(z-accuracy["map"])) for k,z in accuracy.items()})
Path("retest.json").write_text(json.dumps(report,indent=2,allow_nan=False))

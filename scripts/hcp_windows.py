"""Private S1200 temporal extension. Only summary statistics leave memory."""
from threadpoolctl import threadpool_limits


def extract(root,direction):
    base=root/direction
    scan=nib.load(base/"bold.nii.gz")
    assert scan.shape[:3]==(91,109,91)
    np.testing.assert_allclose(scan.affine,[[-2,0,0,90],[0,2,0,-126],[0,0,2,-72],[0,0,0,1]],atol=1e-4)
    ev=sorted((a,b,k) for k in set(Y.flat) for a,b,_ in np.loadtxt(base/(k+".txt"),ndmin=2))
    assert [v[2] for v in ev]==Y[int(direction=="RL")].tolist()
    tr=float(scan.header.get_zooms()[3])
    n=scan.shape[3]
    motion=np.loadtxt(base/"motion.txt")[:,:6]
    dp=np.diff(motion,axis=0,prepend=motion[:1])
    z=np.column_stack([motion-motion.mean(0),dp])
    z=np.column_stack([z,z*z])
    z-=z.mean(0)
    task=regressors(n,tr,[(a,b) for a,b,_ in ev])
    q=np.linalg.qr(task-task.mean(0),mode="reduced")[0]
    assert q.shape==(n,10)
    orth=z-q@(q.T@z)
    np.testing.assert_allclose(q.T@orth,0,atol=1e-7)
    times=np.rint((np.array([e[0] for e in ev])[:,None,None]+
                   np.arange(3)[None,:,None]*8+np.arange(3)*2)/tr).astype(int)
    assert times.min()>=0 and times.max()<n
    grid=np.s_[::3,::3,::3]
    mask=nib.load(base/"mask.nii.gz").get_fdata(dtype=np.float32)[grid]>0
    x=scan.get_fdata(dtype=np.float32,caching="unchanged")[grid].reshape(-1,n).T.copy()
    x[:,~mask.ravel()]=0
    def residual(data,design):
        return data-design.astype(data.dtype)@(np.linalg.pinv(design).astype(data.dtype)@data)
    def maps(data):
        blocks=data[times].mean(2).transpose(1,0,2)
        blocks-=blocks.mean(1,keepdims=True)
        return blocks
    def traces(data):
        return data[times].reshape(10,3,-1).transpose(1,0,2)
    return dict(masked=maps(x),ordinary=maps(residual(x,z)),protected=maps(residual(x,orth)),
                motion=traces(z),preserved=traces(residual(z,orth)))


def run_windows(ids,fetch):
    assert len(set(ids))==len(ids)==100
    train,test=partition(100)
    assert len(train)==60 and len(test)==40 and not np.intersect1d(train,test).size
    values={}
    for i,subject in enumerate(sorted(ids),1):
        record=fetch(subject)
        if not isinstance(record,list) or len(record)!=2:
            stage=record.get("status") if isinstance(record,dict) else None
            if stage not in ("attach_hcp_secrets","checking_motor_objects","fetching",
                             "integrity_error","checking_geometry_and_design"):
                stage="input_error"
            raise RuntimeError(f"Input gate failed at position {i}: {stage}")
        for key in record[0]:
            block=np.stack([r[key] for r in record])
            assert np.isfinite(block).all()
            values.setdefault(key,[]).append(block)
        if i%5==0:
            print("verified",i,flush=True)
    y=np.unique(Y,return_inverse=True)[1].reshape(2,10)
    scores={}
    for key in list(values):
        x=np.stack(values.pop(key))
        results=[]
        for src in (0,1):
            dst=1-src
            a=x[train,src].transpose(1,0,2,3).reshape(3,600,-1)
            b=x[test,dst].transpose(1,0,2,3).reshape(3,400,-1)
            pred=temporal_predictions(np.concatenate([a,b],axis=1),np.arange(600),np.arange(600,1000),
                                      np.tile(y[src],60),np.tile(y[dst],40),5)
            results.append(pred.reshape(3,3,40,10))
        scores[key]=np.stack(results)
        print("evaluated",key,flush=True)
    out=dict(participants=100,held_out=40,directions=["LR to RL","RL to LR"],
             windows=summarize_windows(scores))
    Path("hcp_windows.json").write_text(json.dumps(out,allow_nan=False,indent=2))

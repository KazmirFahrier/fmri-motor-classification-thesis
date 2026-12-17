"""S1200 transfer. Uses pilot and preflight definitions in private notebook."""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.ndimage import gaussian_filter

ORDERS = ("rh lf t rf lh t lf rh lh rf", "lh rf t lf rh lh t rf rh lf")
Y = np.array([s.split() for s in ORDERS])
SEED = 20260824


def partition(n):
    if n != 100:
        raise ValueError("Incomplete cohort")
    p = np.random.default_rng(SEED).permutation(n)
    return p[:60], p[60:]


def extract(root, direction):
    import nibabel as nib
    base = root / direction
    scan = nib.load(base / "bold.nii.gz")
    assert scan.shape[:3] == (91, 109, 91)
    assert np.allclose(scan.affine, [[-2,0,0,90],[0,2,0,-126],[0,0,2,-72],[0,0,0,1]])
    ev = sorted((a,b,k) for k in set(Y.flat)
                for a,b,_ in np.loadtxt(base / (k+".txt"), ndmin=2))
    assert [e[2] for e in ev] == Y[int(direction=="RL")].tolist()
    motion = np.loadtxt(base / "motion.txt")[:, :6]
    tr = float(scan.header.get_zooms()[3])
    timing = [(a,b) for a,b,_ in ev]
    task = regressors(len(motion), tr, timing)
    w = lss_weights(task, motion).astype("float32")
    x = scan.get_fdata(dtype=np.float32, caching="unchanged")
    maps = np.tensordot(w, x, axes=(1,3))
    del x
    times = np.arange(len(motion))*tr
    segments = [motion[(times>=a)&(times<a+b)] for a,b in timing]
    features = dict(position=np.eye(10), timing=np.column_stack((np.arange(10),timing)),
                    motion=np.stack([np.r_[m.mean(0),m.std(0)] for m in segments]))

    def sample(z):
        return z[:,::3,::3,::3].reshape(10,-1).copy()

    features["raw"] = sample(maps)
    maps -= maps.mean(0)
    features["run"] = sample(maps)
    q = np.arange(10)-4.5
    q /= np.linalg.norm(q)
    features["detrend"] = features["run"] - np.outer(q, q @ features["run"])
    for sigma in (2.,2.8,4.):
        features[str(sigma)] = sample(gaussian_filter(maps,[0]+[sigma/2]*3,mode="reflect"))
    assert all(np.isfinite(z).all() for z in features.values())
    return features


def fit_predict(x, y, train, test):
    a = x[train].reshape(-1,x.shape[-1])
    b = x[test].reshape(-1,x.shape[-1])
    scale = StandardScaler().fit(a)
    a = scale.transform(a).astype(float)
    b = scale.transform(b).astype(float)
    kernel = a @ a.T
    cross = b @ a.T
    for c in (.01,.1,1.,10.):
        model = SVC(kernel="precomputed",class_weight="balanced",C=c)
        model.fit(kernel, np.tile(y,len(train)))
        yield c, model.predict(cross).reshape(len(test),len(y))


def analyze(features, k):
    train,test = partition(len(features["raw"]))
    result = {}
    for src in (0,1):
        dst = 1-src
        keep = (Y!="t") | (k==5)
        y,z = Y[src,keep[src]],Y[dst,keep[dst]]
        best = {}
        for name, data in features.items():
            x = data[:,src][:,keep[src]]
            scores = {}
            for fold in np.split(train,4):
                inner = train[~np.isin(train,fold)]
                for c,p in fit_predict(x,y,inner,fold):
                    scores[c] = scores.get(c,0)+int((p==y).sum())
            c = max(scores,key=scores.get)
            best[name] = (scores[c],c)
        selected = max(("run","2.0","2.8","4.0"),key=lambda n:best[n][0])
        for name in ("position","timing","motion","raw","run","detrend","smooth"):
            key = selected if name=="smooth" else name
            c = best[key][1]
            a = features[key][train,src][:,keep[src]]
            b = features[key][test,dst][:,keep[dst]]
            x = np.concatenate((a,b))
            pred = next(p for cost,p in fit_predict(x,y,np.arange(60),np.arange(60,100)) if cost==c)
            result.setdefault(name,[]).append(dict(c=c,feature=key,pred=pred.tolist(),
                accuracy=(pred==z).mean(1).tolist()))
    return result


def summarize(result):
    idx = np.random.default_rng(SEED).integers(0,40,(20000,40))
    values = {n:np.array([r["accuracy"] for r in rows]) for n,rows in result.items()}
    out = {}
    for n,a in values.items():
        out[n] = dict(directions=a.mean(1).tolist(),mean=float(a.mean()),
            ci=np.quantile(a.mean(0)[idx].mean(1),[.025,.975]).tolist())
    pvals = {}
    for n,base in (("run","raw"),("smooth","run")):
        delta = values[n]-values[base]
        d = delta.mean(0)
        boot = d[idx].mean(1)
        p = None if np.ptp(d)==0 else float((1+(abs(boot-d.mean())>=abs(d.mean())).sum())/20001)
        key = n+"_gain"
        out[key] = dict(mean=float(d.mean()),directions=delta.mean(1).tolist(),
            ci=np.quantile(boot,[.025,.975]).tolist(),
            simultaneous=np.quantile(boot,[.0125,.9875]).tolist(),p=p)
        pvals[key] = 1. if p is None else p
    adjusted = 0.
    for i,n in enumerate(sorted(pvals,key=pvals.get)):
        adjusted = max(adjusted,min(1.,(2-i)*pvals[n]))
        out[n]["holm"] = adjusted if out[n]["p"] is not None else None
    return out


def run_transfer(ids, fetch):
    from threadpoolctl import threadpool_limits
    assert len(set(ids)) == len(ids) == 100
    values = {}
    with threadpool_limits(2):
        for i,subject in enumerate(sorted(ids)):
            record = fetch(subject)
            if not isinstance(record,list) or len(record)!=2:
                print("input_gate_failed",i+1)
                return
            for name in record[0]:
                values.setdefault(name,[]).append(np.stack([r[name] for r in record]))
            if (i+1)%5==0:
                print("features_ready",i+1,flush=True)
        for name in values:
            values[name] = np.stack(values[name])
        for k in (5,4):
            result = analyze(values,k)
            summary = summarize(result)
            Path(f"private_predictions_{k}.json").write_text(json.dumps(result))
            Path(f"summary_{k}.json").write_text(json.dumps(summary))
            print("transfer",k,json.dumps(summary),flush=True)

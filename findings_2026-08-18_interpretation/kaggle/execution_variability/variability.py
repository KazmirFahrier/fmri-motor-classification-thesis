"""Private Kaggle analysis. Package event measurements only in the private staging copy."""
import json
import hashlib
import base64
import zlib
from pathlib import Path
import numpy as np
import pandas as pd

payload = "PRIVATE_PAYLOAD"
raw = zlib.decompress(base64.b64decode(payload))
pairs = json.loads(raw)
def read(name):
    path, = Path("/kaggle/input").rglob(name)
    return pd.read_csv(path)

audit=read("private_audit.csv")
response=read("responses.csv").set_index(["subject","run","start"])
assert len(audit)==139 and audit.unresolved.sum()==47 and len(response)==1488
unresolved=set(zip(audit.subject_id[audit.unresolved],audit.run_id[audit.unresolved],audit.event_start[audit.unresolved]))
assert len(pairs["discordant"])==67 and len(pairs["controls"])==36
rows=[]
metrics=["fd","delayed_fd","peak_fd","dvars","strength","coherence","opposite","observed_decoder","residual_decoder"]
seen=set()
for group in ["discordant","controls"]:
    for scan,a,b in pairs[group]:
        s=scan.split("_")[0]
        run=int(scan.split("-")[-1])
        ka,kb=(s,run,a["tr"]),(s,run,b["tr"])
        assert a["tr"]+b["tr"]==224 and a["label"]==b["label"]
        assert ka not in seen and kb not in seen
        seen.update([ka,kb])
        u,v=response.loc[ka],response.loc[kb]
        assert u.arm==v.arm==a["label"] and v.correct==1
        assert np.isclose(a["mirror"],b["mirror"])
        if group=="discordant":
            assert u.persistent==1 and ((ka in unresolved)==(u.observed_decoder<=0))
            tag="target" if ka in unresolved else "other"
        else:
            assert u.correct==1 and ka[2]<kb[2]
            tag="control"
        row=dict(subject=s,group=tag,run=run,arm=a["label"],early=int(ka[2]<kb[2]),
                 mirror=a["mirror"],mirror_positive=int(v.observed_decoder>0),
                 opposite_exceeds_mirror=int(a["opposite"]>a["mirror"]),
                 mirror_opposite_exceeds=int(b["opposite"]>b["mirror"]))
        for key in metrics:
            left,right=(a[key],b[key]) if key in a else (u[key],v[key])
            row[key+"_a"]=left
            row[key+"_b"]=right
            row[key]=left-right
            row[key+"_abs"]=abs(left-right)
        rows.append(row)
df=pd.DataFrame(rows)
assert (df.group=="target").sum()==26
rng=np.random.default_rng(20261213)
out=dict(input_sha256=hashlib.sha256(raw).hexdigest())
for label,g in df.groupby("group"):
    people=g.groupby("subject").mean(numeric_only=True)
    n=len(people)
    w=rng.multinomial(n,np.ones(n)/n,size=20000)/n
    result=dict(n=len(g),people=n,first=int((g.run==1).sum()),forearm=int((g.arm==2).sum()),
                earlier=int(g.early.sum()),mirror_positive=int(g.mirror_positive.sum()),
                opposite_exceeds_mirror=int(g.opposite_exceeds_mirror.sum()),
                mirror_opposite_exceeds=int(g.mirror_opposite_exceeds.sum()),
                mirror=float(people.mirror.mean()))
    for key in metrics:
        diff=people[key].to_numpy()
        result[key]=[float(people[key+"_a"].mean()),float(people[key+"_b"].mean()),
                     float(diff.mean()),*np.percentile(w@diff,[2.5,97.5]).tolist(),
                     int((g[key]>0).sum()),float(people[key+"_abs"].mean())]
    out[label]=result

# Resample people jointly across groups so shared people stay together.
subjects=sorted(df.subject.unique())
n=len(subjects)
weights=rng.multinomial(n,np.ones(n)/n,size=20000)
keys=["mirror"]+[k+"_abs" for k in metrics]+["opposite","coherence","fd"]
means={}
for label,g in df.groupby("group"):
    z=g.groupby("subject")[keys].mean().reindex(subjects)
    denom=weights@z.mirror.notna().astype(float).to_numpy()
    assert denom.min()>0
    means[label]=(z.mean().to_numpy(),weights@z.fillna(0).to_numpy()/denom[:,None])
for label in ["other","control"]:
    delta=means["target"][0]-means[label][0]
    bounds=np.percentile(means["target"][1]-means[label][1],[2.5,97.5],axis=0)
    out["versus_"+label]={k:list(values) for k,values in zip(keys,zip(delta,*bounds))}
df.to_csv("private_pairs.csv",index=False)
Path("variability.json").write_text(json.dumps(out,allow_nan=False,indent=2))
print("Verified 26 target pairs, 41 comparison pairs and 36 controls")

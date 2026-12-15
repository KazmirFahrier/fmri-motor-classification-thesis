"""Package the specialist replay and imaging reliability features for Kaggle."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
src = root / "specialist"
dest = root / "reliability"
dest.mkdir(exist_ok=True)
meta = json.loads((src / "kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-reliability",
            title="Thesis Arm Reliability", code_file="reliability.py")
code = (src / "specialist.py").read_text().split('report["results"]={}')[0]
def insert(anchor, extra):
    global code
    assert code.count(anchor)==1
    code=code.replace(anchor,anchor+"\n"+extra)

insert("shape=(5,len(y))", """quality=np.full((*shape,3),np.nan)
def cosine(a,b):
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-10)
""")
insert('            block=np.empty((len(y),grid**3),dtype="f")',
       '            features=np.empty((len(y),3))')
insert('                    block[start:end]=seq.mean(1)', '''                    features[start:end]=np.column_stack([
                        cosine(seq[:,:4].mean(1),seq[:,4:].mean(1)),
                        cosine(seq[:,::2].mean(1),seq[:,1::2].mean(1)),
                        np.sqrt(np.mean(block[start:end]**2,axis=1))])''')
insert('                evaluate_fold(i,block)', '''                va_ids=splits[i]["val_idx"]
                quality[i//6,va_ids]=features[va_ids]''')
code += (scripts / "reliability_kaggle.py").read_text()
compile(code, "reliability.py", "exec")
(dest / "reliability.py").write_text(code)
(dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")

"""Package only. Stage private covariates outside the repository."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zlib

scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"reliability"
dest=root/"correlated"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-correlated",title="Thesis Arm Correlated",
            code_file="correlated.py")
code=(src/"reliability.py").read_text().split("from sklearn.linear_model import LogisticRegression\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.metrics import roc_auc_score, brier_score_loss")[0]
assert "def summarize(" in code and "def association(" not in code
code=code.replace("quality=np.full((*shape,3),np.nan)","""quality=np.full((*shape,3),np.nan)
spatial=np.full((*shape,3),np.nan)
""" + (scripts/"correlated_kaggle.py").read_text().split("# ANALYSIS")[0])
anchor="                quality[i//6,va_ids]=features[va_ids]"
assert code.count(anchor)==1
code=code.replace(anchor,anchor+"\n                measure(block,va_ids,i//6)")
code+=(scripts/"correlated_kaggle.py").read_text().split("# ANALYSIS")[1]
compile(code,"correlated.py","exec")
metadata=json.dumps(meta,indent=2)+"\n"
(dest/"correlated.py").write_text(code)
(dest/"kernel-metadata.json").write_text(metadata)
if len(sys.argv)>1:
    motion,stage=map(Path,sys.argv[1:])
    assert meta["is_private"] and not meta["enable_internet"]
    assert scripts.parent not in stage.resolve().parents and stage.resolve()!=scripts.parent
    url="https://raw.githubusercontent.com/OpenNeuroDatasets/ds004044/2.0.3/participants.tsv"
    tsv=urllib.request.urlopen(url,timeout=30).read().decode()
    files=sorted(motion.glob("*.motion.json"))
    assert len(files)==62
    fd={f.name.split(".")[0]:[[e["tr"],e["label"],e["fd"],e["delayed_fd"],e["dvars"]]
        for e in json.loads(f.read_text())["events"]] for f in files}
    data=json.dumps([tsv,fd],sort_keys=True).encode()
    print(hashlib.sha256(data).hexdigest())
    stage.mkdir(mode=0o700,exist_ok=False)
    (stage/"kernel-metadata.json").write_text(metadata)
    (stage/"correlated.py").write_text(code.replace("PRIVATE_PAYLOAD",base64.b64encode(zlib.compress(data)).decode()))

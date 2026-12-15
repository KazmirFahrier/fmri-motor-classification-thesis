"""Package a separate frozen sensitivity replay."""
from pathlib import Path
import hashlib,json,sys,base64
scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"joint"
dest=root/"joint_sensitivity"
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-joint-sensitivity",title="Thesis Joint Sensitivity",
            code_file="sensitivity.py")
source=(src/"joint.py").read_bytes()
assert hashlib.sha256(source).hexdigest()=="15826a386228049052bcb0a198b5ce358eb464ac6e5d97ac4298db5029265a96"
protocol=json.loads((scripts.parent/"experiments/confirmation/frozen_protocol.json").read_text())
excluded=protocol["dataset"]["qc60_excluded_subjects"]
code=source.decode().split('report["rerouted"]=')[0]
code+=(scripts/"design_aware_permutation.py").read_text().split("from __future__ import annotations")[1].split("    return groups")[0]+"    return groups\n"
code+="excluded="+repr(excluded)+"\n"+(scripts/"joint_sensitivity_kaggle.py").read_text()
compile(code,"sensitivity.py","exec")
metadata=json.dumps(meta,indent=2)+"\n"
dest.mkdir(exist_ok=True)
(dest/"sensitivity.py").write_text(code)
(dest/"kernel-metadata.json").write_text(metadata)
if len(sys.argv)>1:
    atlas,stage=map(Path,sys.argv[1:])
    data=atlas.read_bytes()
    assert hashlib.sha256(data).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
    assert meta["is_private"] and scripts.parent not in stage.resolve().parents
    stage.mkdir(mode=0o700,exist_ok=False)
    (stage/"sensitivity.py").write_text(code.replace("ARCHIVED_ATLAS",base64.b64encode(data).decode()))
    (stage/"kernel-metadata.json").write_text(metadata)

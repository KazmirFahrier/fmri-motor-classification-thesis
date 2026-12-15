"""Verify frozen source and append independent decision checks and inference."""
import base64,hashlib,json,sys
from pathlib import Path
scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"joint"
dest=root/"joint_validation"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-joint-validation",title="Thesis Joint Validation",
            code_file="validation.py")
frozen=(src/"joint.py").read_bytes()
assert hashlib.sha256(frozen).hexdigest()=="15826a386228049052bcb0a198b5ce358eb464ac6e5d97ac4298db5029265a96"
code=frozen.decode().split('report["rerouted"]=')[0]+(scripts/"joint_validation_kaggle.py").read_text()
compile(code,"validation.py","exec")
metadata=json.dumps(meta,indent=2)+"\n"
(dest/"validation.py").write_text(code)
(dest/"kernel-metadata.json").write_text(metadata)
if len(sys.argv)>1:
    atlas,stage=map(Path,sys.argv[1:])
    data=atlas.read_bytes()
    assert hashlib.sha256(data).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
    assert meta["is_private"] and scripts.parent not in stage.resolve().parents
    stage.mkdir(mode=0o700,exist_ok=False)
    (stage/"validation.py").write_text(code.replace("ARCHIVED_ATLAS",base64.b64encode(data).decode()))
    (stage/"kernel-metadata.json").write_text(metadata)

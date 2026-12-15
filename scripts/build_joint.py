"""Assemble private Kaggle replay, keeping the public source free of atlas data."""
import base64,hashlib,json,sys
from pathlib import Path

scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"regional_detail"
dest=root/"joint"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-joint",title="Thesis Arm Joint",
            code_file="joint.py")
code=(src/"detail.py").read_text().split("def binary(s):")[0]
def insert(anchor,extra):
    global code
    assert code.count(anchor)==1
    code=code.replace(anchor,anchor+"\n"+extra)

insert("arm_score=np.full(shape,np.nan)","leg_competition=np.full((*shape,2),np.nan)")
insert("        margins[:,b,a]=-pairwise[:,col]",
       "    leg_competition[fold_index//6,va]=margins[:,2:,:2].min(2)")
code+=(scripts/"joint_kaggle.py").read_text()
compile(code,"joint.py","exec")
metadata=json.dumps(meta,indent=2)+"\n"
(dest/"joint.py").write_text(code)
(dest/"kernel-metadata.json").write_text(metadata)
if len(sys.argv)>1:
    atlas,stage=map(Path,sys.argv[1:])
    data=atlas.read_bytes()
    assert hashlib.sha256(data).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
    assert meta["is_private"] and scripts.parent not in stage.resolve().parents
    stage.mkdir(mode=0o700,exist_ok=False)
    (stage/"joint.py").write_text(code.replace("ARCHIVED_ATLAS",base64.b64encode(data).decode()))
    (stage/"kernel-metadata.json").write_text(metadata)

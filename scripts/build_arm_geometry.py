"""Package frozen D5 plus an independent diagnostic grid and a fixed adjustment."""
import json
import sys,base64,hashlib
from pathlib import Path

scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"confidence"
dest=root/"arm_geometry"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-geometry",title="Thesis Arm Geometry",
            code_file="geometry.py",enable_internet=True,
            dataset_sources=["kazmirfahrierniloy/thesis-arm-aligned-pairs"])
meta["kernel_sources"].append("kazmirfahrierniloy/thesis-arm-regional-removal")
code=(src/"confidence.py").read_text().split("def summarize(accept,mask):")[0]
network=(root/"motor_networks/networks.py").read_text()
masks=network[network.index("session=requests.Session()"):network.index("series=np.full")]
setup,update,analysis=(scripts/"arm_geometry_kaggle.py").read_text().split("# INSERT")
anchor="def corrected(z,t,vcal):"
code=code.replace(anchor,setup+masks+"\n"+anchor)
anchor='                score[test]=scores_by_method["D"]'
assert code.count(anchor)==1
code=code.replace(anchor,anchor+update)
code=code.replace("                evaluate_fold(i,block)","                fold_index=i\n                evaluate_fold(i,block)")
code+=analysis
compile(code,"geometry.py","exec")
(dest/"geometry.py").write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
if len(sys.argv)>1:
    atlas,stage=map(Path,sys.argv[1:])
    data=atlas.read_bytes()
    assert hashlib.sha256(data).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
    assert meta["is_private"] and scripts.parent not in stage.resolve().parents
    stage.mkdir(mode=0o700,exist_ok=False)
    (stage/"geometry.py").write_text(code.replace("ARCHIVED_ATLAS",base64.b64encode(data).decode()))
    (stage/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")

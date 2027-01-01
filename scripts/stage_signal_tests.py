"""Extend the pinned protected job. Staging and subject files stay private."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
mode,dest,ref=sys.argv[1],Path(sys.argv[2]).resolve(),sys.argv[3]
assert mode in ("evidence","mistiming")
subprocess.run([sys.executable,here/"stage_incremental.py","protected",dest,ref],check=True)
target=dest/"controls.py"
assert hashlib.sha256(target.read_bytes()).hexdigest()=="623b997b9f4239bdf07fffb9461ae5367858740f903ef80a98765d1e2775ecfd"
src=target.read_text()
meta=dest/"kernel-metadata.json"
config=json.loads(meta.read_text())
owner=config["id"].split("/")[0]
config.update(id=owner+"/thesis-motion-"+mode,title="Thesis Motion "+mode.title(),
              enable_internet=mode=="mistiming")
config["kernel_sources"].append(owner+"/thesis-motion-protected")
assert config["is_private"]
code=src.split("paths = {p.stem:")[0]+"""
paths={}
protected_paths={}
for path in root.rglob("sub-*.npz"):
    if path.stem not in subjects:
        continue
    with np.load(path) as data:
        table=protected_paths if "protected_motion" in data else paths
        assert path.stem not in table
        table[path.stem]=path
assert sorted(paths)==sorted(protected_paths)==subjects
prior=json.loads(next(root.rglob("protected.json")).read_text())
"""
shared=src[src.index("weights = np.random.default_rng(20261231"):src.index("def adjust(")]
shared=shared.replace('work/(sub+".npz") if key.startswith("protected_") or key.startswith("roi") else paths[sub]',
                      'protected_paths[sub] if key.startswith("protected_") else paths[sub]')
assert "protected_paths[sub]" in shared
code+=shared
if mode=="evidence":
    inc=(here/"motion_incremental.py").read_text()
    code+="\nfrom sklearn.linear_model import LogisticRegression\n"
    code+=inc[inc.index("def scores("):inc.index("def predictions(")]
    code+=(here/"time_transfer.py").read_text()
else:
    adjust=src[src.index("def adjust("):src.index("def scan(")]
    code+=adjust.replace("def adjust(z,start):","def adjust(z,start,offset):").replace(
        "design-=design.mean(0)","design=np.roll(design,offset,axis=0)\n    design-=design.mean(0)")
code+="\n"+(here/("motion_"+mode+".py")).read_text()
compile(code,mode,"exec")
target.write_text(code)
meta.write_text(json.dumps(config,indent=2))
print(hashlib.sha256(target.read_bytes()).hexdigest())

"""Assemble private jobs without changing the original controls pipeline."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
mode, dest, refs = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3])
assert mode in ("timing", "projection")
subprocess.run([sys.executable, here/"stage_clean_motor.py", dest,
                refs/"res-02_desc-brain_T1w.nii.gz"], check=True)
target = dest/"controls.py"
assert hashlib.sha256(target.read_bytes()).hexdigest()=="41c11c935746619331ce1f7b23bf1cc8f103cf741c19435ffce6cc9bd15e7cce"
src = target.read_text()
meta = dest/"kernel-metadata.json"
config = json.loads(meta.read_text())
config.update(id=config["id"].split("/")[0]+"/thesis-motion-"+mode,
              title="Thesis Motion "+mode.title(), enable_internet=mode=="timing")
config["kernel_sources"].append(config["id"].split("/")[0]+"/thesis-clean-motor")
assert config["is_private"]


def replace(text, old, new):
    assert text.count(old)==1, old
    return text.replace(old,new)


code = src.split("def scan(")[0]
if mode=="timing":
    atlas = (refs/"res-02_atlas-HOCPA_desc-th25_dseg.nii.gz").read_bytes()
    assert hashlib.sha256(atlas).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
    code = replace(code, "return dict(strict=dist>2, core=dist>6, edge=abs(dist)<=6, far=dist< -6)",
                   "return dist>2, affine_transform(atlas,grid,output_shape=image.shape[:3],order=0)")
    code += f"\nATLAS = {base64.b64encode(atlas)!r}\n"
else:
    code = replace(code,"    model = SVC(C=1e-4", """    x,v = project_and_audit(x,v,tr,va)
    model = SVC(C=1e-4""")
code += "\n"+src[src.index("def fit_controls("):src.index("def run_controls(")]
code += "\n"+(here/"motion_shared.py").read_text()
code += "\n"+(here/("motion_"+mode+".py")).read_text()
compile(code,mode,"exec")
target.write_text(code)
meta.write_text(json.dumps(config,indent=2))
print(hashlib.sha256(target.read_bytes()).hexdigest())

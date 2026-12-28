"""Assemble a private Kaggle script outside the repository."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

scripts = Path(__file__).resolve().parent
dest = Path(sys.argv[1]).resolve()
if dest.is_relative_to(scripts.parent):
    raise ValueError("Stage outside the repository")
subprocess.run([sys.executable, scripts / "stage_scale.py", dest], check=True)
meta = dest / "kernel-metadata.json"
data = json.loads(meta.read_text())
assert data["is_private"]
owner = data["id"].split("/")[0]
data.update(id=owner+"/thesis-region-scaling", title="Thesis Region Scaling")
data["kernel_sources"].append(owner+"/thesis-arm-regional-removal")
meta.write_text(json.dumps(data, indent=2))
prior = scripts.parent / "findings_2026-08-18_interpretation/experiments/movement_pairs.results.json"
ref = json.loads(prior.read_text())["bands"]["full"]
expected = {k: {s: ref[k][s]["repeats"] for s in ("fixed", "voxel")}
            for k in ("arms_binary", "legs_binary", "forearm", "upper_arm", "left_leg", "right_leg")}
target = dest / data["code_file"]
code = target.read_text().split("def study():")[0]
assert code.count("y.ravel(), t\n") == 1
code = code.replace("y.ravel(), t\n", "y.ravel(), subjects\n")
body = (scripts / "region_scale.py").read_text()
references = {}
for name in ("res-02_atlas-HOCPA_desc-th25_dseg.nii.gz", "res-02_desc-brain_T1w.nii.gz"):
    content = (Path(sys.argv[2]) / name).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if f'"{digest}"' not in body:
        raise ValueError(f"Unexpected reference: {name}")
    references[digest] = base64.b64encode(content).decode("ascii")
code += f"\nEXPECTED = {expected!r}\nREFERENCES = {references!r}\n" + body
compile(code, "region_scale", "exec")
target.write_text(code)

"""Bundle frozen calibration folds for Kaggle. No local analysis."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src = root/"calibration_efficiency"
meta = json.loads((src/"kernel-metadata.json").read_text())
old = (src/meta["code_file"]).read_text()
meta["kernel_sources"].append(meta["id"])
slug = "thesis-arm-personal-boundary"
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Arm Personal Boundary",
            code_file=slug+".py",is_private=True,enable_gpu=False,enable_internet=False)
setup = old[:old.index("report = dict(primary=")].replace("work/'efficiency.", "work/'boundary.")
model = old[old.index("def patches(x):"):old.index("                d = personal[2]-personal[3]")]
loop = old[old.index("with threadpool_limits(limits=3)"):old.index("def summarize(data,mask)")]
before,body,after = (scripts/"personal_boundary_kaggle.py").read_text().split("# BUNDLE")
code = "\n".join([setup,before,model,body,loop,after])
compile(code,slug,"exec")
dest = root/"personal_boundary"
dest.mkdir(exist_ok=True)
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest)

"""Reuse the exact packaged five run model. No numeric work on the host."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src = root/"functional_alignment"
meta = json.loads((src/"kernel-metadata.json").read_text())
old = (src/meta["code_file"]).read_text()
meta["kernel_sources"].append(meta["id"])
slug = "thesis-arm-calibration-efficiency"
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Arm Calibration Efficiency",
            code_file=slug+".py",is_private=True,enable_gpu=False,enable_internet=False)
setup = old[:old.index("methods = ['frozen'")]
save = old[old.index("def save(stage)"):old.index("methods = ['frozen'")]
assert save and "def save(stage)" in setup
setup = setup.replace("work/'alignment.", "work/'efficiency.")
model = old[old.index("def patches(x):"):old.index("    result = dict(arm_vote=margin")]
loop = old[old.index("with threadpool_limits(limits=3)"):old.index("require(all((p>=0)")]
before,body,after = (scripts/"calibration_efficiency_kaggle.py").read_text().split("# BUNDLE")
code = "\n".join([setup,before,model,body,loop,after])
compile(code,slug,"exec")
dest = root/"calibration_efficiency"
dest.mkdir(exist_ok=True)
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest)

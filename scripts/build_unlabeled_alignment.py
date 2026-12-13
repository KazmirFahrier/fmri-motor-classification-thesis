"""Package the prior frozen model, without running any analysis locally."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src = root/"calibration_efficiency"
meta = json.loads((src/"kernel-metadata.json").read_text())
old = (src/meta["code_file"]).read_text()
meta["kernel_sources"].append(meta["id"])
slug = "thesis-arm-unlabeled-alignment"
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Arm Unlabeled Alignment",
            code_file=slug+".py",is_private=True,enable_gpu=False,enable_internet=False)
setup = old[:old.index("paths = list(Path('/kaggle/input').rglob('alignment.json'))")]
setup = setup.replace("work/'efficiency.", "work/'unlabeled.")
model = old[old.index("def patches(x):"):old.index("    seed = i//6")]
loop = old[old.index("with threadpool_limits(limits=3)"):old.index("require(np.array_equal(frozen,prior")]
compare = old[old.index("def compare(a,b,mask)"):old.index("def summarize(data,mask)")]
before,body,after = (scripts/"unlabeled_alignment_kaggle.py").read_text().split("# BUNDLE")
code = "\n".join([setup,before,model,body,loop,compare,after])
compile(code,slug,"exec")
dest = root/"unlabeled_alignment"
dest.mkdir(exist_ok=True)
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest)

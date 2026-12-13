"""Package the existing Kaggle replay without processing data locally."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src = root/"unlabeled_alignment"
meta = json.loads((src/"kernel-metadata.json").read_text())
old = (src/meta["code_file"]).read_text()
slug = "thesis-arm-semisupervised"
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Arm Semisupervised",
            code_file=slug+".py",is_private=True,enable_gpu=False,enable_internet=False)
setup = old[:old.index("budgets = {2:10,5:1}")].replace("work/'unlabeled.", "work/'semi.")
model = old[old.index("def patches(x):"):old.index("    seed = i//6")]
loop = old[old.index("with threadpool_limits(limits=3)"):old.index("data = {'frozen':frozen==y")]
before,body,after = (scripts/"semisupervised_kaggle.py").read_text().split("# BUNDLE")
code = "\n".join([setup,before,model,body,loop,after])
compile(code,slug,"exec")
dest = root/"semisupervised"
dest.mkdir(exist_ok=True)
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest)

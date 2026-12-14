"""Package the archived D5 computation and the new comparisons. No local fitting."""
import json
from pathlib import Path

scripts=Path(__file__).resolve().parent
base=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=base/"personal_boundary"
dest=base/"representations"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
old=(src/meta["code_file"]).read_text()
meta["kernel_sources"][-1]=meta["id"]
meta.update(id="kazmirfahrierniloy/thesis-arm-representations",title="Thesis Arm Representations",
            code_file="representations.py")
before,fold,update,after=(scripts/"representations_kaggle.py").read_text().split("# INSERT")
code=old[:old.index("budgets = {")].replace("work/'boundary.","work/'progress.")
code+=before+old[old.index("def corrected("):old.index("    for subject in np.unique(people[va])")]
code+=fold+old[old.index("    for subject in np.unique(people[va])"):old.index("                idx = va[test]")]
code+=update+old[old.index("    report['folds'].append(dict(split=sp"):old.index("require(np.array_equal(frozen,prior")]
code+=after
compile(code,"representations.py","exec")
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")

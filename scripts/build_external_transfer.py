"""Package the frozen boundary model with source filter comparisons."""
import json
from pathlib import Path
scripts=Path(__file__).resolve().parent
base=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=base/"personal_boundary"
dest=base/"transfer/target"
dest.mkdir(parents=True,exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
old=(src/meta["code_file"]).read_text()
meta["kernel_sources"][-1]=meta["id"]
meta["kernel_sources"].append("kazmirfahrierniloy/thesis-external-filters")
meta.update(id="kazmirfahrierniloy/thesis-arm-transfer",title="Thesis Arm Transfer",code_file="transfer.py")
before,update,after=(scripts/"external_transfer_kaggle.py").read_text().split("# INSERT")
code=old[:old.index("budgets = {")].replace("work/'boundary.","work/'progress.")
body=old[old.index("def corrected("):old.index("                idx = va[test]")]
body=body.replace("    require(base.tolist()", "    if method=='window': require(base.tolist()")
body=body.replace("    for subject in np.unique(people[va]):",
                  "    if method not in ('window','pooled','shuffled'): return\n    for subject in np.unique(people[va]):")
code+=before+body+update+after
compile(code,"transfer.py","exec")
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")

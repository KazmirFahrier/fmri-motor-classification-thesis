"""Package exact D5 computation for the training only residual experiment."""
import json
from pathlib import Path
scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"transfer/target"
dest=root/"residual_transfer"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
old=(src/meta["code_file"]).read_text()
meta.update(id="kazmirfahrierniloy/thesis-residual-transfer",title="Thesis Residual Transfer",code_file="residual.py")
before,body=(scripts/"residual_transfer_kaggle.py").read_text().split("# INSERT")
code=old[:old.index("budgets={")]+before+old[old.index("def corrected("):old.index("def evaluate(i,block)")]
code+="def compute(block,tr,va,fold=None):\n    check_split(records,tr,va)\n"
code+=old[old.index("    mu,sd = standardize(block,tr)"):old.index("    seed = i//6",old.index("def evaluate(i,block)"))].replace("if method=='window':","if fold is not None:")
code+="    score=np.full(len(va),np.nan)\n    correction=np.full((2,len(va)),np.nan)\n"
loop=old[old.index("    for subject in np.unique(people[va]):"):old.index("                idx=va[test]")]
loop=loop[:loop.index("                vote[seed")]+loop[loop.index("                arms = cal"):]
code+=loop+body
compile(code,"residual.py","exec")
(dest/"residual.py").write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")

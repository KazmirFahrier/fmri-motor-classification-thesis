"""Package frozen D5 replay and confidence analysis for Kaggle."""
from pathlib import Path
import json

scripts = Path(__file__).resolve().parent
root = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
src = root / "residual_transfer"
dest = root / "confidence"
dest.mkdir(exist_ok=True)
meta = json.loads((src / "kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-confidence", title="Thesis Arm Confidence",
            code_file="confidence.py")
meta["kernel_sources"].remove("kazmirfahrierniloy/thesis-external-filters")
old = (src / "residual.py").read_text()
custom = (scripts / "confidence_kaggle.py").read_text()
before, evaluate, analysis = custom.split("# INSERT")
replay = old[old.index("def corrected("):old.index("                # Fit residuals")]
replay = replay.replace("margin = model.decision_function(kernel)[:,-1]",
                        "pairwise = model.decision_function(kernel)\n    margin = pairwise[:,-1]")
replay = replay.replace("    correction=np.full((2,len(va)),np.nan)", "")
loop = old[old.index("with threadpool_limits(limits=3):", old.index("def evaluate_fold")):
           old.index("assert sorted(f[\"index\"]")]
loop = "".join(line for line in loop.splitlines(True) if "extras" not in line or "del block" in line)
loop = loop.replace("del block,extras", "del block")
code = old[:old.index("budgets={")] + before + replay + evaluate + loop + analysis
compile(code, "confidence.py", "exec")
(dest / "confidence.py").write_text(code)
(dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")

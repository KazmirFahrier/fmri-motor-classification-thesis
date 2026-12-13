"""Package the frozen pipeline for Kaggle. No local training or image access."""
from pathlib import Path
import json

scripts = Path(__file__).resolve().parent
base = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
source = base / "prediction_recovery"
meta = json.loads((source/"kernel-metadata.json").read_text())
protocol = (source/meta["code_file"]).read_text().split("EXPECTED = json.loads(")[0]
registration = (scripts/"map_arm_specificity.py").read_text().split("def register(")[1].split("def project(")[0]
slug = "thesis-arm-regional-removal"
dest = base/"regional_removal"
dest.mkdir(exist_ok=True)
meta["kernel_sources"] = [v for v in meta["kernel_sources"] if "grid48" not in v]+[meta["id"]]
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Arm Regional Removal",code_file=slug+".py",
            enable_internet=True,enable_gpu=False,is_private=True)
code = protocol+"\ndef register("+registration+"\n"+(scripts/"regional_removal_kaggle.py").read_text()
compile(code,slug,"exec")
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest,meta["id"])

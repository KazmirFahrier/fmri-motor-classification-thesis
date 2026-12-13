"""Package frozen protocol and arm experiment without running it locally."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
base = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
source = base/"prediction_recovery"
meta = json.loads((source/"kernel-metadata.json").read_text())
protocol = (source/meta["code_file"]).read_text().split("EXPECTED = json.loads(")[0]
slug = "thesis-movement-specific-arms"
dest = base/"movement_specific"
dest.mkdir(exist_ok=True)
meta["kernel_sources"] = [k for k in meta["kernel_sources"] if "grid48" not in k]+[meta["id"]]
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Movement Specific Arms",
            code_file=slug+".py",enable_internet=False,enable_gpu=False,is_private=True)
code = protocol+"\n"+(scripts/"movement_specific_kaggle.py").read_text()
compile(code,slug,"exec")
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest)

"""Bundle the frozen replay, split checks and summaries without processing data."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
base = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
source = base/"prediction_recovery"
meta = json.loads((source/"kernel-metadata.json").read_text())
protocol = (source/meta["code_file"]).read_text().split("EXPECTED = json.loads(")[0]
slug = "thesis-arm-functional-alignment"
dest = base/"functional_alignment"
dest.mkdir(exist_ok=True)
meta["kernel_sources"] = [k for k in meta["kernel_sources"] if "grid48" not in k]+[meta["id"]]
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Arm Functional Alignment",
            code_file=slug+".py",enable_internet=False,enable_gpu=False,is_private=True)
prev = (scripts/"movement_specific_kaggle.py").read_text()
setup = prev[:prev.index("methods = ")]
saving = prev[prev.index("def save("):prev.index("def specialist(")].replace("movement.","alignment.")
loop = prev[prev.index("with threadpool_limits"):prev.index("summary['specific_vs_paired']")]
experiment,stats = (scripts/"functional_alignment_kaggle.py").read_text().split("# INSERT FROZEN LOOP")
code = "\n".join([protocol,setup,saving,experiment,loop,stats,prev[prev.index("report['summary']"):]])
compile(code,slug,"exec")
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest)

"""Package only. No local data or image processing."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src = root/"functional_alignment"
meta = json.loads((src/"kernel-metadata.json").read_text())
old = (src/meta["code_file"]).read_text()
meta["kernel_sources"] = [k for k in meta["kernel_sources"] if 'nativesmooth' not in k]+[
    meta['id'],'kazmirfahrierniloy/thesis-arm-regional-removal']
slug = "thesis-arm-spatial-correspondence"
meta.update(id="kazmirfahrierniloy/"+slug,title="Thesis Arm Spatial Correspondence",
            code_file=slug+".py",is_private=True,enable_gpu=False,enable_internet=True)
setup = old[:old.index('def save(stage)')]
regional = (scripts/"regional_removal_kaggle.py").read_text()
fetch = regional[:regional.index('def checkpoint(')]+regional[regional.index('def reference('):regional.index('def regions(')]
code = "\n".join([setup,fetch,(scripts/"spatial_correspondence_kaggle.py").read_text()])
compile(code,slug,"exec")
dest = root/"spatial_correspondence"
dest.mkdir(exist_ok=True)
(dest/meta["code_file"]).write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(dest)

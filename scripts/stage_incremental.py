"""Assemble private Kaggle jobs from the archived control decoder."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
mode, dest, ref = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
assert mode in ("incremental", "protected")
subprocess.run([sys.executable, here/"stage_clean_motor.py", dest, ref], check=True)
target = dest/"controls.py"
assert hashlib.sha256(target.read_bytes()).hexdigest()=="41c11c935746619331ce1f7b23bf1cc8f103cf741c19435ffce6cc9bd15e7cce"
src = target.read_text()
meta = dest/"kernel-metadata.json"
config = json.loads(meta.read_text())
owner = config["id"].split("/")[0]
config.update(id=owner+"/thesis-motion-"+mode, title="Thesis Motion "+mode.title(),
              enable_internet=mode=="protected")
config["kernel_sources"].append(owner+"/thesis-clean-motor")
assert config["is_private"]
code = src.split("def scan(")[0]
code += "\n"+src[src.index("def fit_controls("):src.index("def run_controls(")]
shared = (here/"motion_shared.py").read_text()
assert shared.count('key.startswith("shift_")')==1
code += "\n"+shared.replace('key.startswith("shift_")','key.startswith("protected_")')
code += "\n"+(here/("motion_"+mode+".py")).read_text()
compile(code,mode,"exec")
target.write_text(code)
meta.write_text(json.dumps(config,indent=2))
print(hashlib.sha256(target.read_bytes()).hexdigest())

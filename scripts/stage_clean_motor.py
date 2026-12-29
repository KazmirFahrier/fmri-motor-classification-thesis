"""Build the private controls job from the archived decoder and motion estimator."""
import base64
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
dest = Path(sys.argv[1]).resolve()
if dest.is_relative_to(here.parent):
    raise ValueError("Use a private staging directory")
ref = Path(sys.argv[2]).read_bytes()
assert hashlib.sha256(ref).hexdigest() == "d61f82b5b17ff0fffb19ddc1566da398cbc7dd335d97e7410f09e9caa0f7b0af"
archive = here.parent / "findings_2026-08-18_interpretation/kaggle"
audit = (archive / "specialist_audit/audit.py").read_text()
native = (archive / "nativesmooth/shard0/thesis-nativesmooth-shard0.py").read_text()
order = (here / "check_event_file_order.py").read_text()
motion = (here / "measure_arm_pairs.py").read_text()


def section(src, start, end):
    return src[src.index(start):src.index(end, src.index(start))]


compute = section(audit, "def corrected(", "def evaluate_fold(")
compute = compute.replace("return final,margins", "return base, apply_balanced_assignment(scores,va,records),final,margins")
assert "return base, apply_balanced" in compute
code = "\n".join([
    motion.split("def measure(")[0],
    section(native, "import csv", "def main("),
    section(order, "RUNS = range", "def fetch("),
    section(audit, "from collections import defaultdict", "def load_sharded("),
    section(audit, "def outer_splits(", "def mean_smooth("),
    section(audit, "def balanced_assign_group(", "def balanced_accuracy("),
    section(audit, "def require(", "def metrics("), compute,
    f"TEMPLATE = {base64.b64encode(ref)!r}",
    (here / "clean_motor.py").read_text()
])
compile(code, "controls", "exec")
meta = json.loads((archive / "specialist_audit/kernel-metadata.json").read_text())
owner = meta["id"].split("/")[0]
meta.update(id=owner+"/thesis-clean-motor", title="Thesis Clean Motor", code_file="controls.py",
            is_private=True, enable_internet=True, enable_gpu=False, dataset_sources=[],
            kernel_sources=[owner+"/thesis-"+k for k in ("frozen-prediction-recovery","arm-regional-removal")])
dest.mkdir(mode=0o700)
(dest / "controls.py").write_text(code)
(dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(hashlib.sha256(code.encode()).hexdigest())

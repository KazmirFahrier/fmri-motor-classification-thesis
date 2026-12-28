"""Extend the corrected discovery probe in a new private staging directory."""
import json
from pathlib import Path
import subprocess
import sys

scripts = Path(__file__).resolve().parent
dest = Path(sys.argv[1]).resolve()
subprocess.run([sys.executable, scripts / "stage_subspace.py", "discovery", dest], check=True)
meta = dest / "kernel-metadata.json"
data = json.loads(meta.read_text())
assert data["is_private"]
data.update(id=data["id"].split("/")[0]+"/thesis-movement-pairs", title="Thesis Movement Pairs")
meta.write_text(json.dumps(data, indent=2))
prior = scripts.parent / "findings_2026-08-18_interpretation/experiments/subspace_discovery.results.json"
expected = {name: {k: row[k]["repeats"] for k in ("fixed", "voxel")}
            for name, row in json.loads(prior.read_text())["bands"].items()}
target = dest / data["code_file"]
code = target.read_text()
for old, new in [
    ("    # Remove only", '    probe("full", full, cross, labels)\n    # Remove only'),
    ("        if name in BANDS:", "        probe(name, train, test, labels)\n        if name in BANDS:"),
    ("        answers, row[key]", "        PAIRS.clear()\n        answers, row[key]"),
    ('        pred.update({key + ":"', '        answers.update(PAIRS)\n        pred.update({key + ":"'),
    ("            ratios.append(ratio)", "            collect(i, test, pred)\n            ratios.append(ratio)"),
    ('    Path("subspace_discovery.json")', '    result = report(y, result)\n    Path("movement_pairs.json")'),
    ("with threadpool_limits(2):\n    study()", (scripts / "movement_pairs.py").read_text()
     + f"\nPRIOR = {expected!r}\nwith threadpool_limits(2):\n    study()")
]:
    assert code.count(old) == 1, old
    code = code.replace(old, new)
compile(code, "pairs", "exec")
target.write_text(code)

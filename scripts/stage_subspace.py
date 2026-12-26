"""Stage private rank probes without modifying archived analyses."""
import json
from pathlib import Path
import subprocess
import sys

from stage_hcp_scale import stage

scripts = Path(__file__).resolve().parent
cohort, dest = sys.argv[1], Path(sys.argv[2]).resolve()
if cohort not in ("discovery", "hcp") or dest.is_relative_to(scripts.parent):
    raise ValueError("Use discovery or hcp and a private path outside the repository")
root = scripts.parent / "findings_2026-08-18_interpretation/experiments"
prior = json.loads((root / f"geometry_{cohort}.results.json").read_text())
expected = {k: prior["curves"]["1.0"]["scores"][k]["repeats"] for k in ("fixed", "voxel")}
body = (scripts / "class_subspace.py").read_text() + f"\nEXPECTED = {expected!r}\n"


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError("Review archived entry point")
    return src.replace(old, new)


if cohort == "discovery":
    subprocess.run([sys.executable, scripts / "stage_scale.py", dest], check=True)
    meta = dest / "kernel-metadata.json"
    data = json.loads(meta.read_text())
    data.update(id=data["id"].split("/")[0]+"/thesis-class-subspace",
                title="Thesis Class Subspace")
    meta.write_text(json.dumps(data, indent=2))
    target = dest / data["code_file"]
    code = replace(target.read_text(), "\n\nstudy()",
                   "\n\n" + body + "\nwith threadpool_limits(2):\n    study()")
    code = replace(code, "(1e-4, 1e-4))", "(1e-4, 1e-4), test_labels=y[test])")
    code = replace(code, "scale_discovery.json", "subspace_discovery.json")
    compile(code, "discovery", "exec")
    target.write_text(code)
else:
    stage(Path(sys.argv[3]), dest)
    target = dest / "transfer.ipynb"
    doc = json.loads(target.read_text())
    cell = doc["cells"][-1]
    code = replace("".join(cell["source"]), "\nrun_scale(", "\n" + body + "\nrun_scale(")
    code = replace(code, "cs, hcp=True)", "cs, hcp=True, test_labels=np.tile(Y[dst], 40))")
    code = replace(code, "scale_hcp.json", "subspace_hcp.json")
    compile(code, "hcp", "exec")
    cell["source"] = code.splitlines(True)
    target.write_text(json.dumps(doc))

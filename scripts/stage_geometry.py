"""Build private jobs on the same loaders and split definitions as scale controls."""
import json
from pathlib import Path
import subprocess
import sys

from stage_hcp_scale import stage

scripts = Path(__file__).resolve().parent
cohort, dest = sys.argv[1], Path(sys.argv[2]).resolve()
if cohort not in ("discovery", "hcp") or dest.is_relative_to(scripts.parent):
    raise ValueError("Specify discovery or hcp and a new private destination outside Git")
results = scripts.parent / "findings_2026-08-18_interpretation/experiments"
scores = json.loads((results / f"scale_{cohort}.results.json").read_text())["scores"]
expected = {k: v["repeats"] for k, v in scores.items()}
extension = (scripts / "feature_geometry.py").read_text() + f"\nEXPECTED = {expected!r}\n"


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError("Archived entry point changed")
    return code.replace(before, after)


if cohort == "discovery":
    subprocess.run([sys.executable, scripts / "stage_scale.py", dest], check=True)
    meta = dest / "kernel-metadata.json"
    data = json.loads(meta.read_text())
    data.update(id=data["id"].split("/")[0]+"/thesis-feature-geometry",
                title="Thesis Feature Geometry")
    meta.write_text(json.dumps(data, indent=2))
    target = dest / data["code_file"]
    code = replace_once(target.read_text(), "\n\nstudy()",
                        "\n\n" + extension + "\nwith threadpool_limits(2):\n    study()")
    code = replace_once(code, "scale_discovery.json", "geometry_discovery.json")
    compile(code, "geometry", "exec")
    target.write_text(code)
else:
    stage(Path(sys.argv[3]), dest)
    target = dest / "transfer.ipynb"
    doc = json.loads(target.read_text())
    cell = doc["cells"][-1]
    code = replace_once("".join(cell["source"]), "\nrun_scale(", "\n" + extension + "\nrun_scale(")
    code = replace_once(code, "scale_hcp.json", "geometry_hcp.json")
    code = replace_once(code, "    return dict(aggregate(acc),",
                        "    variance = decompose(values['raw'], np.broadcast_to(Y, (100, 2, 10)))\n"
                        "    return dict(aggregate(acc), variance=variance,")
    compile(code, "geometry", "exec")
    cell["source"] = code.splitlines(True)
    target.write_text(json.dumps(doc))

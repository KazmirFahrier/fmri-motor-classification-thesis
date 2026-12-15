"""Append an audit to the frozen specialist without modifying its predictions."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
src = root / "specialist"
dest = root / "specialist_audit"
dest.mkdir(exist_ok=True)
meta = json.loads((src / "kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-specialist-audit",
            title="Thesis Arm Specialist Audit", code_file="audit.py")
base = (src / "specialist.py").read_text()
code = base[:base.index('report["results"]={}')] + (scripts / "specialist_audit_kaggle.py").read_text()
compile(code, "audit.py", "exec")
(dest / "audit.py").write_text(code)
(dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")

"""Bundle the archived reader and matched classifier into a private Kaggle script."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = root / "findings_2026-08-18_interpretation/kaggle/event_context"
out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
meta = json.loads((base / "kernel-metadata.json").read_text())
meta.update(id=meta["id"].split("/")[0] + "/thesis-run-variance",
            title="Thesis Run Variance", code_file="variance.py",
            is_private=True, enable_internet=False)
reader = (base / "context.py").read_text().split("def evaluate(")[0]
body = (root / "scripts/run_variance.py").read_text().split("# Kaggle body\n")[1]
(out / "variance.py").write_text(reader + body)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))

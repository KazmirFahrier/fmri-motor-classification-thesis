"""Assemble the private corrected discovery experiment outside the repository."""
import json
from pathlib import Path
import sys

scripts = Path(__file__).resolve().parent
base = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
out = Path(sys.argv[1]).resolve()
native = (base / "nativesmooth/shard0/thesis-nativesmooth-shard0.py").read_text()
order = (scripts / "check_event_file_order.py").read_text()
reader = (base / "event_context/context.py").read_text().split("def evaluate(")[0]
reader = reader.replace("    blocks, labels", "    repaired = set()\n    blocks, labels")
reader = reader.replace("            blocks.append", """            if path.stem in EVENT_FILE_FOR_SCAN:
                assert path.stem not in repaired
                seq, rows = rebuild(path.stem, seq, rows)
                y = np.array([r["class_id"] for r in rows])
                repaired.add(path.stem)
            blocks.append""")
reader = reader.replace("    assert len(subjects)", "    assert repaired == set(EVENT_FILE_FOR_SCAN)\n    assert len(subjects)")
assert "rebuild(path.stem" in reader and "assert repaired ==" in reader
variance = (scripts / "run_variance.py").read_text().split("def scale(")[0]
code = "\n".join([reader, native[native.index("import csv"):native.index("def main(")],
                   order[order.index("RUNS = range"):order.index("def fetch(")],
                   variance, (scripts / "scale_control.py").read_text(),
                   (scripts / "scale_discovery.py").read_text()])
compile(code, "scale.py", "exec")
meta = json.loads((base / "event_context/kernel-metadata.json").read_text())
meta.update(id=meta["id"].split("/")[0] + "/thesis-corrected-scale",
            title="Thesis Corrected Scale", code_file="scale.py",
            is_private=True, enable_internet=True)
out.mkdir(mode=0o700)
(out / "scale.py").write_text(code)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))

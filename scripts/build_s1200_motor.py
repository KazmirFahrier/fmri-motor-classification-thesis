"""Generate outside the repository. Never publish the generated pilot notebook."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def build(dest, subject):
    dest = dest.resolve()
    if dest.is_relative_to(ROOT) or not (subject.isdigit() and len(subject)==6):
        raise ValueError("Use a private output path and one verified ID")
    dest.mkdir(mode=0o700)
    audit = (ROOT/"findings_2026-08-18_interpretation/kaggle/hcp_motor_pilot/pilot.py").read_text()
    audit = audit.split("def main():")[0]
    logic = (ROOT/"scripts/s1200_motor.py").read_text()
    run = f"""report = pilot({subject!r})
print(report)
Path('s1200_status.json').write_text(json.dumps(report,indent=2))
"""
    cells = [dict(cell_type="code", source=src.splitlines(True), metadata={},
                  outputs=[], execution_count=None) for src in (audit,logic,run)]
    notebook = dict(cells=cells,nbformat=4,nbformat_minor=4,
                    metadata={"kernelspec":dict(name="python3",display_name="Python 3",language="python")})
    meta = dict(id="kazmirfahrier/thesis-s1200-motor-pilot", title="Thesis S1200 Motor Pilot",
                code_file="pilot.ipynb", language="python", kernel_type="notebook",
                is_private=True, enable_gpu=False, enable_internet=True,
                dataset_sources=[],kernel_sources=[],competition_sources=[])
    (dest/"pilot.ipynb").write_text(json.dumps(notebook))
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]),input().strip())

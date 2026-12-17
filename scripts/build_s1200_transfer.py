"""Generate private version 7 from a roster on stdin, outside Git."""
import hashlib
import json
import re
import sys
from pathlib import Path

from build_s1200_motor import ROOT

PIN = "e4d6e2f49660d86d34e2b4769691df66e91f5f3a"
HASHES = {
    "findings_2026-08-18_interpretation/kaggle/hcp_preflight/preflight.py":
        "df8ac19f71885d7fc2ef37ab794cab4f73ab82aaa7d06821c261fa89d1544bb3",
    "scripts/s1200_transfer.py":
        "0bee5c91185042be17629908875e94276dd76766b9c47452433677c69a0e4d24",
}


def build(dest, ids):
    dest = dest.resolve()
    if dest.is_relative_to(ROOT) or len(set(ids)) != 100 or len(ids) != 100:
        raise ValueError("Require private destination and 100 distinct subjects")
    if not all(re.fullmatch("[0-9]{6}", s) for s in ids):
        raise ValueError("Invalid roster")
    audit = (ROOT/"findings_2026-08-18_interpretation/kaggle/hcp_motor_pilot/pilot.py").read_text()
    source = (ROOT/"scripts/s1200_motor.py").read_text()
    fetch = source.replace("def pilot(subject):", "def fetch(subject):")
    fetch, count = re.subn('        return dict\\(report,status="eligible_pilot".*',
        '            return [extract(root,d) for d in ("LR","RL")]', fetch)
    if count != 1 or "def fetch(subject):" not in fetch:
        raise ValueError("Review pilot changes")
    code = [audit.split("def main():")[0], fetch]
    for file, digest in HASHES.items():
        data = (ROOT/file).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Check out analysis files at " + PIN)
        code.append(data.decode().split("def smoke():")[0])
    code.append(f"run_transfer({sorted(ids)!r},fetch)")
    cells = []
    for src in code:
        compile(src, "private", "exec")
        cells.append(dict(cell_type="code", source=src.splitlines(True), metadata={},
                          outputs=[], execution_count=None))
    dest.mkdir(mode=0o700)
    (dest/"transfer.ipynb").write_text(json.dumps(dict(cells=cells,nbformat=4,
        nbformat_minor=4,metadata={"kernelspec":dict(name="python3",display_name="Python 3",language="python")})))


if __name__ == "__main__":
    build(Path(sys.argv[1]), re.split(r"[,\s]+",sys.stdin.read().strip()))

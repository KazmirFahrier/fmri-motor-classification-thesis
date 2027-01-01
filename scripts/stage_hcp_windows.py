"""Extend the pinned S1200 transfer notebook using private roster and metadata."""
import hashlib
import json
from pathlib import Path
import sys
from stage_hcp_scale import stage

here=Path(__file__).resolve().parent
src,metadata,dest=map(Path,sys.argv[1:])
stage(src,dest)
meta=json.loads(metadata.read_text())
assert meta["is_private"] is True and meta["id"]=="kazmirfahrier/thesis-s1200-motor-pilot"
assert meta["enable_internet"] and not meta["dataset_sources"] and not meta["kernel_sources"]
doc=json.loads((dest/"transfer.ipynb").read_text())
cell=doc["cells"][-1]
tail="".join(cell["source"]).split("\nrun_scale(")
assert len(tail)==2
body="\n".join((here/f).read_text() for f in ("time_transfer.py","hcp_windows.py"))
code=body+"\nwith threadpool_limits(2):\n    run_windows("+tail[1]
compile(code,"private","exec")
cell["source"]=code.splitlines(True)
(dest/"transfer.ipynb").unlink()
assert Path(meta["code_file"]).name==meta["code_file"]
(dest/meta["code_file"]).write_text(json.dumps(doc))
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))
print("Private notebook validated",hashlib.sha256(body.encode()).hexdigest())

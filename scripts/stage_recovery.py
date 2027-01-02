"""Build only private jobs from pinned local stages, never commit the stages."""
import base64
import hashlib
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
mode,source,dest=sys.argv[1:4]
source,dest=Path(source),Path(dest)
meta=json.loads((source/"kernel-metadata.json").read_text())
assert meta["is_private"] is True
file=source/meta["code_file"]
assert file.parent==source and not dest.exists()
dest.mkdir(mode=0o700)
if mode=="bridge":
    assert meta["id"]=="kazmirfahrier/thesis-s1200-motor-pilot"
    doc=json.loads(file.read_text())
    cell=doc["cells"][-1]
    body,end="".join(cell["source"]).split("\nwith threadpool_limits(2):\n    run_windows(")
    assert hashlib.sha256(body.encode()).hexdigest()=="f093f4a9db72d64f52787a380d687d0181faae0c4fd4781975702a28f3a1d2f7"
    code=body.split("def run_windows(")[0]
    code=code.replace("return dict(masked=maps(x)", "record_overlap(z,orth)\n    return dict(masked=maps(x)")
    code+=(here/"recovery_association.py").read_text()
    code+=(here/"recovery_bridge.py").read_text()+"\nwith threadpool_limits(2):\n    bridge("+end
    compile(code,mode,"exec")
    cell["source"]=code.splitlines(True)
    assert all(not c.get("outputs") for c in doc["cells"])
    (dest/file.name).write_text(json.dumps(doc))
else:
    src=file.read_text()
    expected={"increment":"dbd083b037eccbed882ebb36c532a0707bfa2f6819f98a3214650e056930e2a2",
              "regions":"a0b4d2ed7a29b08d2045c39e6ae0b9026c5ee199867c0cb658de4fefc65db361"}
    assert hashlib.sha256(src.encode()).hexdigest()==expected[mode]
    owner=meta["id"].split("/")[0]
    meta.update(id=owner+"/thesis-recovery-"+mode,title="Thesis Recovery "+mode.title())
    if mode=="increment":
        code=src.split("def temporal_predictions(")[0]
    else:
        atlas=Path(sys.argv[4]).read_bytes()
        assert hashlib.sha256(atlas).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
        code=src.split("def scan(sub,")[0].replace("return dict(strict=dist>2","return dict(grid=grid,strict=dist>2")
        code+="\nATLAS="+repr(base64.b64encode(atlas))+"\n"
        code+=(here/"recovery_association.py").read_text()
    code+=(here/("recovery_"+mode+".py")).read_text()
    compile(code,mode,"exec")
    (dest/file.name).write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest())
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))

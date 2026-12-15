"""Stage regional analysis using the archived D5 and atlas loader."""
import base64,hashlib,json,sys
from pathlib import Path
scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"arm_geometry"
dest=root/"regional_detail"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-regional-detail",title="Thesis Regional Detail",
            code_file="detail.py")
code=(src/"geometry.py").read_text().split('assert np.isin(adjusted')[0]
code=code[:code.index("                # Add a fixed quarter")]+code[code.index("    assert np.isfinite(score).all()"):]
code=code.replace("np.abs(score)","score")
assert 'final].min(1),score' in code
code+=(scripts/"regional_detail_kaggle.py").read_text()
compile(code,"detail.py","exec")
metadata=json.dumps(meta,indent=2)+"\n"
(dest/"detail.py").write_text(code)
(dest/"kernel-metadata.json").write_text(metadata)
if len(sys.argv)>1:
    atlas,stage=map(Path,sys.argv[1:])
    data=atlas.read_bytes()
    assert hashlib.sha256(data).hexdigest()=="b34746e73c87de08ca92503d5bf2aaee2b1e481925a271397c63686237a16b41"
    assert meta["is_private"] and scripts.parent not in stage.resolve().parents
    stage.mkdir(mode=0o700,exist_ok=False)
    (stage/"detail.py").write_text(code.replace("ARCHIVED_ATLAS",base64.b64encode(data).decode()))
    (stage/"kernel-metadata.json").write_text(metadata)

"""Reuse the verified public scan loader for a separate mechanism check."""
from pathlib import Path
import json
scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"transfer/source"
dest=root/"detail_retest"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-detail-retest",title="Thesis Detail Retest",
            code_file="retest.py")
code=(src/"source.py").read_text()
code=code[:code.index("table=tsv")]+code[code.index("jobs=["):code.index("with ThreadPoolExecutor")]+code[code.index("def extract(job)"):code.index("    avg=x.mean(1)")]
code+='    return x,img.shape[:3],img.affine,tr,ev,lab,digest.hexdigest()\n'
code+=(scripts/"detail_retest_kaggle.py").read_text()
compile(code,"retest.py","exec")
(dest/"retest.py").write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")

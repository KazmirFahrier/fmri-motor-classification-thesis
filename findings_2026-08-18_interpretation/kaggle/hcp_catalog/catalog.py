"""Check the official public catalog only. No accounts, subjects or scans."""
import hashlib
import io
import json
import re
from pathlib import Path

import requests
try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader

url = ("https://humanconnectome.org/storage/app/media/documentation/"
       "HCP-YA2025/HCP-YA_2025_Release_Appendix_III.pdf")
response = requests.get(url, timeout=60)
response.raise_for_status()
data = response.content
assert data.startswith(b"%PDF")
pdf = PdfReader(io.BytesIO(data))
pages = "".join(pdf.pages[i].extract_text() for i in (55,56))
text = re.sub(r"\s+", "", pages)
counts = {}
for direction, following in (("LR","tfMRI_MOTOR_RL"), ("RL","tfMRI_RELATIONAL_LR")):
    run = "tfMRI_MOTOR_"+direction
    section = text.split(run,1)[1].split(following,1)[0]
    expected = [run+"_hp0_clean_rclean_tclean.nii.gz", "brainmask_fs.2.nii.gz",
                "Movement_Regressors.txt", "lh.txt","rh.txt","lf.txt","rf.txt","t.txt"]
    # The tongue filename must not be a suffix of another filename.
    counts[direction] = sum(bool(re.search(r"(?<![a-zA-Z0-9_])"+re.escape(f),section))
                            for f in expected)
report = dict(source=url, document_sha256=hashlib.sha256(data).hexdigest(),
              catalog_matches=counts, expected_per_run=8, imaging_access_tested=False,
              participant_files_downloaded=0)
print(report)
Path("catalog.json").write_text(json.dumps(report,indent=2))

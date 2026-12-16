"""Kaggle metadata audit only; do not load images or score outcomes."""
import requests, json, csv, collections, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def check(j):
    p,s=j
    stem=f"sub-MSC{p:02d}_ses-func{s:02d}_task-motor_run-01"
    key=f"sub-MSC{p:02d}/ses-func{s:02d}/func/{stem}_events.tsv"
    errors=[]
    for source in ["https://s3.amazonaws.com/openneuro.org/ds000224/",
                   "https://raw.githubusercontent.com/OpenNeuroDatasets/ds000224/1.0.4/"]:
        try:
            r=requests.get(source+key,timeout=30)
            rows=list(csv.DictReader(r.text.splitlines(),delimiter="\t"))
            counts=collections.Counter(row["trial_type"] for row in rows)
            errors.append([r.status_code,dict(counts),len(r.content),r.text[:75]])
            if len(counts)==5 and set(counts.values())=={2}:
                if len(errors)==1:
                    return None
        except Exception as e:
            errors.append([type(e).__name__])
    return [j,errors]
with ThreadPoolExecutor(5) as pool:
    result=list(pool.map(check,[(p,s) for p in range(1,11) for s in range(1,11)]))
Path("audit.json").write_text(json.dumps([x for x in result if x]))

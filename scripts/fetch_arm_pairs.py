import json
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from audit_arm_errors import verified_events, require

def assemble(predictions, schedules):
    data, lookup, _, keys, order, ids, groups, grid = verified_events(predictions, schedules)
    p = np.full((5,len(keys)), -1)
    for i, fold in enumerate(data['folds']):
        p[i//6,np.array(order)[fold['val_idx']]] = fold['independent']
    runs = {}
    count = 0
    for i,s in enumerate(ids):
        for r in range(6):
            events = []
            for c in [2,3]:
                for k in grid[i,r,c]:
                    _,before,after = lookup[keys[k]]
                    events.append(dict(tr=keys[k][2], label=c, before=before, after=after,
                                       swapped=bool((p[:,k]==(c^1)).all()), correct=bool((p[:,k]==c).all())))
            n = sum(any(e['swapped'] for e in pair) and any(e['correct'] for e in pair)
                    for pair in [events[:2],events[2:]])
            if n:
                runs[f'{s}_ses-1_task-motor_run-{r+1:02d}'] = events
                count += n
    require(count==67, "Pair mismatch")
    return runs

def fetch(name):
    dest = root/(name+'_bold.nii.gz')
    if dest.exists():
        return
    url = 'https://s3.amazonaws.com/openneuro.org/ds004044/'+name.split('_')[0]+'/ses-1/func/'+dest.name
    tmp = dest.with_suffix('.part')
    subprocess.run(['curl','-fsSL','--retry','2','--max-time','180','-o',str(tmp),url],check=True)
    require(tmp.stat().st_size>10000000, 'Short response')
    tmp.rename(dest)
    print(name,dest.stat().st_size,flush=True)

if __name__=='__main__':
    root = Path(sys.argv[1])
    runs = assemble(Path(sys.argv[2]),Path(sys.argv[3]))
    (root/'runs.json').write_text(json.dumps(runs,indent=2))
    print(len(runs),len({k.split('_')[0] for k in runs}),flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, runs))

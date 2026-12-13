"""Kaggle packaging only. Keep the previous decoder and fold assignments."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent/'findings_2026-08-18_interpretation/kaggle'
src = root/'personal_boundary'
meta = json.loads((src/'kernel-metadata.json').read_text())
old = (src/meta['code_file']).read_text()
meta['kernel_sources'].append(meta['id'])
slug = 'thesis-arm-personal-timing'
meta.update(id='kazmirfahrierniloy/'+slug,title='Thesis Arm Personal Timing',
            code_file=slug+'.py',is_private=True,enable_gpu=False,enable_internet=False)
setup = old[:old.index('report = dict(primary=')].replace("work/'boundary.", "work/'timing.")
model = old[old.index('def corrected('):old.index('        for k,nchoices in budgets.items():')]
cal = old[old.index('        for k,nchoices in budgets.items():'):old.index('                b = margin[test]')]
loop = old[old.index('with threadpool_limits(limits=3)'):old.index('paths = list(Path(\'/kaggle/input\').rglob(\'efficiency.json\'))')]
loop = loop.replace('block,labels,recs = load_and_preprocess(', 'seq,labels,recs = sequences(').replace(
    '            for i in indices:', '            block = seq.mean(axis=1,dtype=np.float32)\n            for i in indices:').replace('del block','del block,seq')
before,person,body,after = (scripts/'personal_timing_kaggle.py').read_text().split('# BUNDLE')
code = "\n".join([setup,before,model,person,cal,body,loop,after])
compile(code,slug,'exec')
dest = root/'personal_timing'
dest.mkdir(exist_ok=True)
(dest/meta['code_file']).write_text(code)
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
print(dest)

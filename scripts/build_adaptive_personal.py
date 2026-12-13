"""Bundle exact frozen SVM, alignment and evaluation loaders for Kaggle."""
from pathlib import Path
import json

scripts = Path(__file__).resolve().parent
root = scripts.parent/'findings_2026-08-18_interpretation/kaggle'
src = root/'personal_boundary'
meta = json.loads((src/'kernel-metadata.json').read_text())
old = (src/meta['code_file']).read_text()
meta['kernel_sources'].append(meta['id'])
slug = 'thesis-arm-adaptive-personal'
meta.update(id='kazmirfahrierniloy/'+slug,title='Thesis Arm Adaptive Personal',
            code_file=slug+'.py',is_private=True,enable_gpu=False,enable_internet=False)
setup = old[:old.index('report = dict(primary=')].replace("work/'boundary.","work/'adaptive.")
model = old[old.index('def corrected('):old.index('        for k,nchoices in budgets.items():')]
loop = old[old.index('with threadpool_limits(limits=3)'):old.index('paths = list(Path(\'/kaggle/input\').rglob(\'efficiency.json\'))')]
before,body,after = (scripts/'adaptive_personal_kaggle.py').read_text().split('# BUNDLE')
code = '\n'.join([setup,before,model,body,loop,after])
compile(code,slug,'exec')
dest = root/'adaptive_personal'
dest.mkdir(exist_ok=True)
(dest/meta['code_file']).write_text(code)
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
print(dest)

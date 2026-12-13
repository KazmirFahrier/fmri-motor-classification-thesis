"""Package a private Kaggle follow up using saved scores and split maps."""
from pathlib import Path
import json
scripts = Path(__file__).resolve().parent
root = scripts.parent/'findings_2026-08-18_interpretation/kaggle'
meta=json.loads((root/'spatial_correspondence/kernel-metadata.json').read_text())
slug='thesis-arm-directional-check'
meta['kernel_sources']=[meta['id']]+[s for s in meta['kernel_sources'] if 'prediction-recovery' in s]
meta.update(id='kazmirfahrierniloy/'+slug,title='Thesis Arm Directional Check',
            code_file=slug+'.py',enable_internet=False)
dest=root/'directional_check'
dest.mkdir(exist_ok=True)
src=(scripts/'spatial_correspondence_kaggle.py').read_text()
code=src[src.index('def unit(z):'):src.index('def adjusted(')]
body=(scripts/'directional_check_kaggle.py').read_text()
full=body.replace('# INSERT ASSOCIATION',code)
compile(full,slug,'exec')
(dest/meta['code_file']).write_text(full)
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
print(dest)

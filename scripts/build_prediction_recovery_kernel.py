"""Instrument the archived joint experiment without changing model selection or fitting."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from build_design_null_kernel import replace_once

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'findings_2026-08-18_interpretation'


def build(output):
    original = BASE / 'kaggle/joint_preprocessing_nested/thesis-joint-preprocessing-nested.py'
    archive = BASE / 'experiments/joint_preprocessing_nested.raw.json'
    provenance = BASE / 'kaggle/design_aware_pipeline_null/build_provenance.json'
    checks = ROOT / 'scripts/prediction_recovery_checks.py'
    source = original.read_text()
    expected = json.loads(archive.read_text())
    record_hash = json.loads(provenance.read_text())['expected_record_sha256']
    prefix = checks.read_text() + '\n' + f'EXPECTED = json.loads({json.dumps(expected)!r})\n'
    prefix += f'EXPECTED_RECORD_HASH = {record_hash!r}\n'
    prefix += "import platform, scipy, sklearn\n"
    prefix += "recovery = {'status': 'partial', 'records': [], 'folds': [], 'environment': "
    prefix += "{'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}\n"
    prefix += "recovery['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()\n"
    source = replace_once(source, 'blocks, candidates, anchors = {}, [], {}',
                          prefix + '\nblocks, candidates, anchors = {}, [], {}')
    source = replace_once(source, 'class_count = int(y.max()) + 1',
        "require(record_digest(records) == EXPECTED_RECORD_HASH, 'Public record digest changed')\n"
        "require(len(records) == 2976 and np.array_equal(y, [r['class_id'] for r in records]), 'Invalid labels')\n"
        "require(all(np.isfinite(b).all() for b in blocks.values()), 'Nonfinite features')\n"
        "recovery['records'] = records\nclass_count = int(y.max()) + 1")
    source = replace_once(source, 'for split in splits:\n    inner = inner_splits',
        "for split in splits:\n    check_split(records, split['train_idx'], split['val_idx'])\n    inner = inner_splits")
    source = replace_once(source, '        for isp in inner:\n            s = svm_scores',
        "        for isp in inner:\n            check_split(records, isp['train_idx'], isp['val_idx'])\n"
        "            require(set(isp['train_idx']) | set(isp['val_idx']) == set(split['train_idx']), 'Inner split escaped training set')\n"
        "            s = svm_scores")
    marker = '    print(f"{split[\'split\']} selected {best} -> "'
    insertion = '''    recovered_fold = {
        'split': split['split'], 'train_idx': split['train_idx'].tolist(),
        'val_idx': val_idx.tolist(), 'inner_candidate_means': means,
        'selected_candidate': best, 'decision_scores': s.tolist(),
        'independent': s.argmax(axis=1).astype(np.int64).tolist(),
        'balanced': apply_balanced_assignment(s, val_idx, records).tolist(),
    }
    position = len(recovery['folds'])
    for rule in ('independent', 'balanced'):
        require(abs(nested[rule][-1] - EXPECTED['nested_folds'][rule][position]) <= 1e-12,
                'Archived outer score failed reconstruction')
    recovery['folds'].append(recovered_fold)
    Path('/kaggle/working/prediction_recovery.progress.json').write_text(json.dumps(recovery))
'''
    source = replace_once(source, marker, insertion + marker)
    source += '''
recovery['status'] = 'complete'
audit = audit_predictions(recovery, EXPECTED, EXPECTED_RECORD_HASH)
Path('/kaggle/working/prediction_recovery.json').write_text(json.dumps(recovery))
Path('/kaggle/working/prediction_recovery.audit.json').write_text(json.dumps(audit, indent=2))
print('PREDICTION RECOVERY PASSED: 30 folds, 62 subjects, 2976 events', flush=True)
'''
    ast.parse(source)
    output.mkdir(parents=True, exist_ok=True)
    code = output / 'thesis-frozen-prediction-recovery.py'
    code.write_text(source)
    meta = json.loads((original.parent / 'kernel-metadata.json').read_text())
    meta.update(id='kazmirfahrierniloy/thesis-frozen-prediction-recovery',
                title='Thesis frozen prediction recovery', code_file=code.name)
    (output / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    manifest = {'purpose': 'Frozen reproduction and descriptive error audit, not new tuning',
                'expected_record_sha256': record_hash,
                'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (original, archive, provenance, checks)},
                'code_sha256': hashlib.sha256(code.read_bytes()).hexdigest()}
    (output / 'build_provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)

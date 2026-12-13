import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from build_prediction_recovery_kernel import build
from prediction_recovery_checks import audit_predictions, check_split, record_digest


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'findings_2026-08-18_interpretation'
spec = importlib.util.spec_from_file_location('frozen_recovery_protocol', BASE / 'kaggle/_lib/protocol.py')
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


class PredictionRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        records = json.loads((BASE / 'experiments/motor_schedule_audit.raw.json').read_text())['four_class_records']
        records.sort(key=lambda r: (r['subject_id'], r['run_id'], r['event_start']))
        cls.payload = {'status': 'complete', 'records': records, 'folds': []}
        for split in protocol.outer_splits(records):
            labels = [records[i]['class_id'] for i in split['val_idx']]
            cls.payload['folds'].append({
                'split': split['split'], 'train_idx': split['train_idx'].tolist(),
                'val_idx': split['val_idx'].tolist(), 'inner_candidate_means': {'first': 1., 'second': 1.},
                'selected_candidate': 'first', 'decision_scores': np.eye(4)[labels].tolist(),
                'independent': labels, 'balanced': labels,
            })
        cls.expected = {'protocol': {'candidates': ['first', 'second']},
                        'selected_counts': {'first': 30, 'second': 0},
                        'nested_folds': {r: [1.] * 30 for r in ('independent', 'balanced')},
                        'per_subject_means': {r: {x['subject_id']: 1. for x in records}
                                              for r in ('independent', 'balanced')}}
        cls.digest = record_digest(records)

    def test_complete_synthetic_reconstruction(self):
        result = audit_predictions(self.payload, self.expected, self.digest)
        self.assertEqual(result['predictions_per_rule'], 14880)
        self.assertEqual(result['rules']['independent']['groups']['all']['balanced_accuracy'], 1.)

    def test_reject_leakage_and_duplicate_indices(self):
        records = [{'subject_id': 'a'}, {'subject_id': 'a'}, {'subject_id': 'b'}]
        for train, val in (([0], [1]), ([0, 0], [2]), ([0], [0, 2]), ([3], [0]), ([], [2])):
            with self.subTest(train=train, val=val), self.assertRaises(ValueError):
                check_split(records, train, val)

    def test_corrupt_exports_fail_closed(self):
        mutations = [
            lambda p: p.update(status='partial'),
            lambda p: p['folds'].pop(),
            lambda p: p['records'][0].update(event_start=999),
            lambda p: p['folds'][0].update(selected_candidate='second'),
            lambda p: p['folds'][0]['decision_scores'][0].__setitem__(0, float('nan')),
            lambda p: p['folds'][0]['independent'].__setitem__(0, 9),
            lambda p: p['folds'][0]['balanced'].__setitem__(0, 9),
            lambda p: p['folds'][0]['val_idx'].reverse(),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                p = deepcopy(self.payload)
                mutate(p)
                audit_predictions(p, self.expected, self.digest)

    def test_generated_model_and_preprocessing_functions_unchanged(self):
        original = (BASE / 'kaggle/joint_preprocessing_nested/thesis-joint-preprocessing-nested.py').read_text()
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp))
            generated = (Path(tmp) / 'thesis-frozen-prediction-recovery.py').read_text()
            old = {n.name: ast.dump(n) for n in ast.parse(original).body if isinstance(n, ast.FunctionDef)}
            new = {n.name: ast.dump(n) for n in ast.parse(generated).body if isinstance(n, ast.FunctionDef)}
            for name, tree in old.items():
                self.assertEqual(tree, new[name], name)
            meta = json.loads((Path(tmp) / 'kernel-metadata.json').read_text())
            self.assertFalse(meta['enable_gpu'])
            self.assertEqual(len(meta['kernel_sources']), 9)

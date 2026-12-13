from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

from audit_design_null_outputs import audit


BASE = Path(__file__).resolve().parents[1] / "findings_2026-08-18_interpretation"


class DesignNullOutputTests(unittest.TestCase):
    def setUp(self):
        files = {
            "result": "experiments/design_aware_pipeline_null.raw.json",
            "progress": "experiments/design_null_progress.raw.json",
            "joint": "experiments/joint_preprocessing_nested.raw.json",
            "smoke": "experiments/exact_pipeline_null_smoke.raw.json",
            "provenance": "kaggle/design_aware_pipeline_null/build_provenance.json",
        }
        self.inputs = {key: json.loads((BASE / path).read_text()) for key,path in files.items()}
        self.inputs["protocol_hash"] = hashlib.sha256((BASE / "kaggle/_lib/protocol.py").read_bytes()).hexdigest()

    def test_complete_run_has_evidence_but_not_external_validation(self):
        result = audit(**self.inputs)
        self.assertEqual(result["exceedances"], 0)
        self.assertEqual(result["p_value"], 1 / 201)
        self.assertEqual(result["maximum_observed_reconstruction_difference"], 0)
        self.assertFalse(result["publication_ready"])

    def test_corrupt_outputs_fail_closed(self):
        mutations = [
            lambda x: x["result"]["null_fold_scores"].pop(),
            lambda x: x["result"]["null_fold_scores"][0].__setitem__(0, float("nan")),
            lambda x: x["result"]["null"].update(p_value=0),
            lambda x: x["result"]["protocol"].update(shuffle_unit="within subject run"),
            lambda x: x["result"]["protocol"].update(record_sha256="wrong"),
            lambda x: x["result"]["protocol"].update(outer_folds=30),
            lambda x: x["progress"].update(completed_folds=5),
            lambda x: x["result"]["observed"]["fold_scores"].__setitem__(0, 0.5),
            lambda x: x["result"].update(observed_reconstruction_passed=False),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                inputs = deepcopy(self.inputs)
                mutate(inputs)
                with self.assertRaises(ValueError):
                    audit(**inputs)

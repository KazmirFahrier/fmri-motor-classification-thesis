from copy import deepcopy
import json
from pathlib import Path
import unittest

from audit_confirmation_outputs import audit


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "findings_2026-08-18_interpretation/experiments"


class ConfirmationAuditTests(unittest.TestCase):
    def setUp(self):
        self.joint = json.loads((EVIDENCE / "joint_preprocessing_nested.raw.json").read_text())
        self.null = json.loads((EVIDENCE / "exact_pipeline_null_smoke.raw.json").read_text())

    def test_retrieved_smoke_matches_but_does_not_establish_readiness(self):
        result = audit(self.joint, self.null)
        self.assertEqual(result["maximum_null_observed_fold_difference"], 0)
        self.assertTrue(result["null_is_smoke_only"])
        self.assertFalse(result["publication_ready"])
        self.assertFalse(result["fresh_model_fit_performed"])
        self.assertAlmostEqual(result["null_p_value"], 1 / 3)

    def test_corrupt_evidence_fails_closed(self):
        mutations = [
            lambda j, n: j["nested_folds"]["independent"].pop(),
            lambda j, n: j["per_subject_means"]["balanced"].pop("sub-42"),
            lambda j, n: j["summary"]["nested"].update(independent=float("nan")),
            lambda j, n: j["protocol"]["candidates"].reverse(),
            lambda j, n: j["selected_counts"].update(grid24_sigma1_4=30),
            lambda j, n: n["protocol"].update(outer_seed=23),
            lambda j, n: n["protocol"].update(c_value=1),
            lambda j, n: n["observed"]["fold_scores"].__setitem__(0, 0.25),
            lambda j, n: n["null"].update(p_value=0.001),
            lambda j, n: n.update(status="complete"),
            lambda j, n: n["null"]["scores"].__setitem__(0, float("inf")),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                joint, null = deepcopy(self.joint), deepcopy(self.null)
                mutate(joint, null)
                with self.assertRaises(ValueError):
                    audit(joint, null)

    def test_candidate_identity_cannot_change_while_preserving_count(self):
        subjects = self.joint["per_subject_means"]["balanced"]
        subjects["invented_subject"] = subjects.pop("sub-02")
        with self.assertRaisesRegex(ValueError, "different subjects"):
            audit(self.joint, self.null)

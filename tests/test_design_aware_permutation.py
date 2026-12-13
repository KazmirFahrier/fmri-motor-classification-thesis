import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from design_aware_permutation import permuted_labels, validate_groups
from build_design_null_kernel import build


class DesignPermutationTests(unittest.TestCase):
    def setUp(self):
        # Published sub-01 run 1 selected events, onsets converted to TRs.
        self.labels = [1, 3, 0, 2, 2, 0, 3, 1]
        self.records = [
            {"subject_id": "sub-01", "run_id": 1, "event_start": t, "class_id": y}
            for t, y in zip([8, 32, 72, 104, 120, 152, 192, 216], self.labels)
        ]

    def test_identity_reproducibility_and_all_conditional_arrangements(self):
        draws = permuted_labels(self.labels, self.records, 200, 20260824)
        self.assertEqual(draws[0], self.labels)
        self.assertEqual(draws, permuted_labels(self.labels, self.records, 200, 20260824))
        self.assertEqual(len({tuple(row) for row in draws}), 4)
        for row in draws:
            self.assertEqual(row, row[::-1])
            self.assertEqual(sorted(row), sorted(self.labels))
            self.assertEqual(set(row[:2]), {1, 3})
            self.assertEqual(set(row[2:4]), {0, 2})

    def test_corrupt_labels_and_timing_fail(self):
        self.records[0]["event_start"] = 9
        with self.assertRaises(ValueError):
            validate_groups(self.labels, self.records)

    def test_unrestricted_shuffle_can_break_the_design(self):
        bad = self.labels.copy()
        bad[0], bad[2] = bad[2], bad[0]
        records = [dict(r, class_id=y) for r, y in zip(self.records, bad)]
        with self.assertRaises(ValueError):
            validate_groups(bad, records)

    def test_row_order_does_not_change_group_membership(self):
        labels = self.labels[::-1]
        records = self.records[::-1]
        draws = permuted_labels(labels, records, 20, 123)
        expected = permuted_labels(self.labels, self.records, 20, 123)
        self.assertEqual(draws, [row[::-1] for row in expected])

    def test_complete_public_schedule_and_generated_kernel(self):
        root = Path(__file__).resolve().parents[1]
        base = root / "findings_2026-08-18_interpretation"
        schedule = json.loads((base / "experiments/motor_schedule_audit.raw.json").read_text())
        records = schedule["four_class_records"]
        labels = [r["class_id"] for r in records]
        self.assertEqual(len(records), 2976)
        self.assertEqual(len(validate_groups(labels, records)), 744)
        draws = permuted_labels(labels, records, 2, 20260824)
        for row in draws:
            mapped_records = [dict(r, class_id=y) for r, y in zip(records, row)]
            self.assertEqual(len(validate_groups(row, mapped_records)), 744)
        with TemporaryDirectory() as directory:
            build(Path(directory))
            generated = Path(directory) / "thesis-design-aware-pipeline-null.py"
            checked_in = base / "kaggle/design_aware_pipeline_null" / generated.name
            self.assertEqual(generated.read_bytes(), checked_in.read_bytes())

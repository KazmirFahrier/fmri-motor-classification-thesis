import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from build_q1_publication_tables import build_rows


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "findings_2026-08-18_interpretation"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paired_inference_rejects_silent_cohort_changes():
    module = load_module("paired", BASE / "scripts/compare_frozen_vs_nested_preprocessing.py")
    with pytest.raises(ValueError, match="identical subject"):
        module.paired_summary({"a": 0.5, "b": 0.6}, {"a": 0.7}, 20, 11)
    with pytest.raises(ValueError, match="Nonfinite"):
        module.paired_summary({"a": 0.5}, {"a": float("nan")}, 20, 11)
    result = module.paired_summary({"a": 0.5, "b": 0.6}, {"a": 0.6, "b": 0.7}, 20, 11)
    assert result["subject_count"] == 2
    assert result["comparison_minus_reference"] == pytest.approx(0.1)


def test_table_includes_joint_result_and_labels_legacy_population():
    closeout = json.loads((ROOT / "experiments/confirmation/investigation_closeout.results.json").read_text())
    confirmation = json.loads((BASE / "experiments/q1_confirmation.results.json").read_text())
    paired = json.loads((BASE / "experiments/frozen_vs_nested_native_smoothing.results.json").read_text())
    rows = build_rows(closeout, confirmation, paired)
    by_name = {row["analysis"]: row for row in rows}
    assert len(rows) == 11
    assert by_name["Legacy neural subject holdout"]["evaluation_population"] == "historical participant holdout"
    joint = by_name["Joint nested spatial preprocessing plus linear SVM"]
    raw = json.loads((BASE / "experiments/joint_preprocessing_nested.raw.json").read_text())
    assert joint["value"] == pytest.approx(np.mean(list(raw["per_subject_means"]["independent"].values())))
    assert "subject mean" in joint["metric"]


def test_subject_splits_and_train_only_standardization_on_synthetic_data():
    protocol = load_module("frozen_protocol", BASE / "kaggle/_lib/protocol.py")
    records = [{"subject_id": f"sub-{s:02d}"} for s in range(62) for _ in range(2)]
    splits = protocol.outer_splits(records)
    assert len(splits) == 30
    for split in splits:
        train_subjects = {records[i]["subject_id"] for i in split["train_idx"]}
        held_subjects = {records[i]["subject_id"] for i in split["val_idx"]}
        assert not train_subjects & held_subjects
        for inner in protocol.inner_splits(records, split["train_idx"]):
            assert set(inner["train_idx"]) | set(inner["val_idx"]) == set(split["train_idx"])
            assert not ({records[i]["subject_id"] for i in inner["train_idx"]}
                        & {records[i]["subject_id"] for i in inner["val_idx"]})
    x = np.arange(248, dtype=np.float32).reshape(124, 2)
    split = splits[0]
    original = protocol.standardize(x, split["train_idx"])
    x[split["val_idx"]] += 1e6
    changed = protocol.standardize(x, split["train_idx"])
    assert all(np.array_equal(a, b) for a, b in zip(original, changed))

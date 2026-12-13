#!/usr/bin/env python3
"""Recompute the conditional null statistics and check saved reconstruction evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

from audit_confirmation_outputs import CANDIDATES, close, require, scores


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "findings_2026-08-18_interpretation"


def audit(result, progress, joint, smoke, provenance, protocol_hash):
    protocol = result["protocol"]
    require(result["status"] == "complete", "Final output is incomplete")
    require(result["observed_reconstruction_passed"] is True, "Reconstruction guard failed")
    expected = {
        "permutations": 200, "permutation_seed": 20260824,
        "outer_folds": 6, "outer_seed": 11, "inner_subject_folds": 4,
        "c_value": 0.0001, "candidates": CANDIDATES,
        "selection_metric": "inner independent balanced accuracy",
        "shuffle_unit": "within subject run condition set with linked mirrored repetitions",
        "null_hypothesis": "no within set label information conditional on selected slots and set membership",
        "record_sha256": provenance["expected_record_sha256"],
        "protocol_library_sha256": protocol_hash,
    }
    for key, value in expected.items():
        require(protocol[key] == value, f"Protocol changed: {key}")
    require(protocol["nominal_chance_comparison_valid"] is False,
            "Conditional null must not be described as nominal chance")
    observed = scores(result["observed"]["fold_scores"], 6, "Observed folds")
    for i, value in enumerate(observed):
        close(value, smoke["observed"]["fold_scores"][i], f"Smoke fold {i}")
        close(value, joint["nested_folds"]["independent"][i], f"Joint fold {i}")
    selected = result["observed"]["selected_candidates"]
    require(selected == smoke["observed"]["selected_candidates"], "Observed selection changed")
    require(dict(Counter(selected)) == result["observed"]["selected_counts"], "Observed counts differ")
    observed_mean = mean(observed)
    close(result["observed"]["balanced_accuracy"], observed_mean, "Observed mean")

    rows = result["null_fold_scores"]
    require(len(rows) == 200, "Expected 200 null fold rows")
    recomputed = [mean(scores(row, 6, f"Null fold row {i}")) for i, row in enumerate(rows)]
    saved = scores(result["null"]["scores"], 200, "Null means")
    for i, (actual, expected_score) in enumerate(zip(saved, recomputed)):
        close(actual, expected_score, f"Null draw {i}")
    draws = result["null"]["selected_candidates_by_draw"]
    require(len(draws) == 200 and all(len(row) == 6 and set(row) <= set(CANDIDATES)
                                    for row in draws), "Invalid null candidate selections")
    require(progress["completed_folds"] == 6 and progress["permutations"] == 200,
            "Progress snapshot is incomplete")
    require(progress["scores_by_draw_and_fold"] == [observed] + rows,
            "Progress scores disagree with final output")
    require(progress["selections"] == [selected] + draws,
            "Progress selections disagree with final output")
    null_mean, null_sd = mean(saved), pstdev(saved)
    exceedances = sum(value >= observed_mean for value in saved)
    p_value = (exceedances + 1) / 201
    for key, value in (("mean", null_mean), ("standard_deviation", null_sd),
                       ("maximum", max(saved)), ("p_value", p_value)):
        close(result["null"][key], value, f"Null {key}")
    return {
        "status": "completed_conditional_null_audit_passed",
        "observed_balanced_accuracy": observed_mean,
        "null_mean": null_mean, "null_standard_deviation": null_sd,
        "null_minimum": min(saved), "null_maximum": max(saved),
        "permutations": 200, "null_folds_per_draw": 6,
        "exceedances": exceedances, "p_value": p_value,
        "p_value_resolution": 1 / 201,
        "maximum_observed_reconstruction_difference": max(
            abs(a-b) for a,b in zip(observed, joint["nested_folds"]["independent"][:6])),
        "progress_and_final_agree": True,
        "mounted_protocol_library_hash_matches": True,
        "record_hash_matches_public_schedule": True,
        "nominal_chance_comparison_valid": False,
        "publication_ready": False,
        "interpretation": "Evidence of within set label information beyond the preserved schedule structure under the amended conditional test.",
        "limitations": [
            "Six fold conditional inference is not the 30 fold headline statistic.",
            "No permutation exceeded observed; 1/201 is finite Monte Carlo resolution, not a claim of a smaller p value.",
            "This test does not correct the complete history of cohort exploration.",
            "It does not establish anatomical causality, online deployment, or external generalization.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    base = args.root / "findings_2026-08-18_interpretation"
    paths = {
        "result": base / "experiments/design_aware_pipeline_null.raw.json",
        "progress": base / "experiments/design_null_progress.raw.json",
        "joint": base / "experiments/joint_preprocessing_nested.raw.json",
        "smoke": base / "experiments/exact_pipeline_null_smoke.raw.json",
        "provenance": base / "kaggle/design_aware_pipeline_null/build_provenance.json",
    }
    inputs = {name: json.loads(path.read_text()) for name, path in paths.items()}
    protocol_hash = hashlib.sha256((base / "kaggle/_lib/protocol.py").read_bytes()).hexdigest()
    payload = audit(**inputs, protocol_hash=protocol_hash)
    payload["sources"] = {name: {"filename": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in paths.items()}
    output = base / "experiments/design_null_audit.results.json"
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

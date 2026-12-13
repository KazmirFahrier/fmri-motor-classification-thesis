#!/usr/bin/env python3
"""Validate retrieved summaries without claiming a fresh fit or external replication."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


CANDIDATES = [
    "grid24_sigma0.0", "grid24_sigma0.7", "grid24_sigma1.1", "grid24_sigma1.4",
    "grid32_sigma0.0", "grid32_sigma1.4", "grid32_sigma1.8", "grid32_sigma2.2",
    "grid48_sigma0.0",
]
TOLERANCE = 1e-12


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def scores(values: list, count: int, name: str) -> list[float]:
    require(len(values) == count, f"{name}: expected {count} scores")
    require(all(isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and 0 <= v <= 1 for v in values),
            f"{name}: scores must be finite probabilities")
    return values


def close(actual: float, expected: float, name: str) -> None:
    require(math.isfinite(actual) and abs(actual - expected) <= TOLERANCE,
            f"{name}: {actual} != {expected}")


def audit(joint: dict, null: dict) -> dict:
    jp, np = joint["protocol"], null["protocol"]
    for protocol in (jp, np):
        require(protocol["candidates"] == CANDIDATES, "Candidate order changed")
        require(protocol["inner_subject_folds"] == 4, "Inner fold count changed")
        require(protocol["selection_metric"] == "inner independent balanced accuracy",
                "Selection metric changed")
    require(jp["outer_folds"] == 30, "Expected 30 joint folds")
    require(np["outer_folds"] == 6 and np["outer_seed"] == 11,
            "Null must use the six seed 11 folds, not a different estimand")
    require(np["c_value"] == 1e-4, "Null SVM C changed")
    require(np["shuffle_unit"] == "within subject run", "Shuffle unit changed")
    require(np["permutation_seed"] == 20260824, "Permutation seed changed")
    count = np["permutations"]
    require(isinstance(count, int) and not isinstance(count, bool) and count > 0,
            "Invalid permutation count")
    require(null["status"] == ("smoke" if count < 200 else "complete"),
            "Null status conflicts with permutation count")

    cohort = None
    summary = {}
    for rule in ("independent", "balanced"):
        values = scores(joint["nested_folds"][rule], 30, rule)
        close(joint["summary"]["nested"][rule], mean(values), f"{rule} fold mean")
        subjects = joint["per_subject_means"][rule]
        require(len(subjects) == 62, f"{rule}: expected 62 subject summaries")
        scores(list(subjects.values()), 62, f"{rule} subject means")
        require({"sub-42", "sub-52"} <= set(subjects), "QC subjects missing")
        if cohort is not None:
            require(set(subjects) == cohort, "Prediction rules have different subjects")
        cohort = set(subjects)
        summary[rule] = {
            "fold_mean_balanced_accuracy": mean(values),
            "subject_mean_balanced_accuracy": mean(subjects.values()),
            "qc60_subject_mean_balanced_accuracy": mean(
                v for s, v in subjects.items() if s not in {"sub-42", "sub-52"}),
        }
    selections = joint["selected_counts"]
    require(set(selections) == set(CANDIDATES), "Selection count candidates differ")
    require(all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                for v in selections.values()) and sum(selections.values()) == 30,
            "Invalid selection counts")
    anchor_errors = {}
    for candidate, anchor in jp["validation_anchors"].items():
        actual = joint["summary"][candidate]["independent"]
        require(math.isfinite(actual), "Nonfinite anchor")
        anchor_errors[candidate] = abs(actual - anchor)
        # Published anchors have only four decimal places, not exact raw scores.
        require(anchor_errors[candidate] <= 0.00005 + TOLERANCE,
                f"{candidate}: does not reconstruct the rounded anchor")
    require(set(anchor_errors) == {"grid24_sigma0.0", "grid32_sigma0.0", "grid48_sigma0.0"},
            "Missing validation anchors")

    observed = null["observed"]
    observed_folds = scores(observed["fold_scores"], 6, "Observed null folds")
    errors = [abs(a - b) for a, b in
              zip(observed_folds, joint["nested_folds"]["independent"][:6])]
    require(max(errors) <= TOLERANCE, "Observed null folds do not match joint folds")
    close(observed["balanced_accuracy"], mean(observed_folds), "Observed mean")
    chosen = observed["selected_candidates"]
    require(len(chosen) == 6 and set(chosen) <= set(CANDIDATES),
            "Invalid observed candidate selections")
    require(dict(Counter(chosen)) == observed["selected_counts"],
            "Observed candidate counts disagree")
    null_scores = scores(null["null"]["scores"], count, "Null draws")
    draws = null["null"]["selected_candidates_by_draw"]
    require(len(draws) == count and all(len(row) == 6 and set(row) <= set(CANDIDATES)
                                      for row in draws), "Incomplete null selections")
    close(null["null"]["mean"], mean(null_scores), "Null mean")
    close(null["null"]["maximum"], max(null_scores), "Null maximum")
    p_value = (1 + sum(v >= mean(observed_folds) for v in null_scores)) / (count + 1)
    close(null["null"]["p_value"], p_value, "Plus one p value")

    return {
        "status": "retrieved_summary_checks_passed",
        "fresh_model_fit_performed": False,
        "publication_ready": False,
        "joint_metrics": summary,
        "subject_count_in_summaries": 62,
        "maximum_null_observed_fold_difference": max(errors),
        "rounded_anchor_absolute_errors": anchor_errors,
        "null_permutations": count,
        "null_p_value": p_value,
        "null_is_smoke_only": count < 200,
        "planned_full_null_numerical_gate_passed": True,
        "historical_null_launch_allowed": False,
        "historical_null_design": "unrestricted shuffling violates verified mirrored acquisition structure",
        "limitations": [
            "Summary checks do not independently verify raw events, labels or split isolation.",
            "Joint output omits per event predictions and per fold selected candidates.",
            "The null targets six seed 11 folds, not the 30 fold headline statistic.",
            "The historical within run shuffle does not preserve the published acquisition design.",
            "Nested selection does not remove selection across the exploratory research history.",
            "External replication and raw artifact reproduction remain outstanding.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--null", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(json.loads(args.joint.read_text()), json.loads(args.null.read_text()))
    payload["sources"] = {
        role: {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for role, path in (("joint", args.joint), ("null", args.null))
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

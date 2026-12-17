#!/usr/bin/env python3
"""Write deterministic hashes for the lightweight publication package."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DEFAULT_FILES = [
    "docs/S1200_MOTOR.md",
    "docs/S1200_DESIGN.md",
    "docs/S1200_TRANSFER.md",
    "docs/S1200_RESULTS.md",
    "scripts/s1200_transfer.py",
    "scripts/build_s1200_transfer.py",
    "tests/test_s1200_transfer.py",
    "scripts/s1200_audit.py",
    "scripts/build_s1200_motor.py",
    "scripts/s1200_motor.py",
    "tests/test_s1200_motor.py",
    "findings_2026-08-18_interpretation/kaggle/hcp_catalog/catalog.py",
    "findings_2026-08-18_interpretation/kaggle/hcp_catalog/kernel-metadata.json",
    "findings_2026-08-18_interpretation/experiments/hcp_catalog.results.json",
    "scripts/build_hcp_audit_fixture.py",
    "findings_2026-08-18_interpretation/experiments/hcp_audit_fixture.results.json",
    "scripts/stage_hcp_motor_pilot.py",
    "tests/test_hcp_motor_pilot.py",
    "findings_2026-08-18_interpretation/kaggle/hcp_motor_pilot/pilot.py",
    "findings_2026-08-18_interpretation/kaggle/hcp_motor_pilot/kernel-metadata.json",
    "findings_2026-08-18_interpretation/experiments/event_context.results.json",
    "scripts/check_event_context.py",
    "docs/HCP_AMENDMENT.md",
    "docs/EVENT_CONTEXT.md",
    "findings_2026-08-18_interpretation/kaggle/event_context/context.py",
    "findings_2026-08-18_interpretation/kaggle/event_context/kernel-metadata.json",
    "findings_2026-08-18_interpretation/kaggle/hcp_preflight/preflight.py",
    "findings_2026-08-18_interpretation/kaggle/hcp_preflight/kernel-metadata.json",
    "findings_2026-08-18_interpretation/experiments/hcp_preflight.results.json",
    "docs/MSC_REPLICATION.md",
    "scripts/check_msc_schedule.py",
    "findings_2026-08-18_interpretation/kaggle/msc_replication/msc.py",
    "findings_2026-08-18_interpretation/kaggle/msc_replication/kernel-metadata.json",
    "findings_2026-08-18_interpretation/experiments/msc_replication.results.json",
    "docs/JOINT_VALIDATION.md",
    "docs/JOINT_SPECIALIST.md",
    "docs/REGIONAL_DETAIL.md",
    "manuscript/tables/personalized_validation.md",
    "scripts/build_joint_table.py",
    "scripts/build_joint_validation.py",
    "scripts/build_joint_sensitivity.py",
    "scripts/joint_validation_kaggle.py",
    "scripts/joint_sensitivity_kaggle.py",
    "scripts/design_aware_permutation.py",
    "experiments/confirmation/frozen_protocol.json",
    "findings_2026-08-18_interpretation/kaggle/joint/joint.py",
    "findings_2026-08-18_interpretation/kaggle/joint/kernel-metadata.json",
    "findings_2026-08-18_interpretation/experiments/joint.results.json",
    "findings_2026-08-18_interpretation/experiments/joint_validation.results.json",
    "findings_2026-08-18_interpretation/experiments/joint_sensitivity.results.json",
    "experiments/confirmation/investigation_closeout.results.json",
    "findings_2026-08-18_interpretation/experiments/frozen_vs_nested_native_smoothing.results.json",
    "findings_2026-08-18_interpretation/experiments/q1_confirmation.results.json",
    "findings_2026-08-18_interpretation/scripts/compare_frozen_vs_nested_preprocessing.py",
    "docs/HCP_EXTERNAL_REPLICATION_PROTOCOL.md",
    "docs/JOURNAL_STRATEGY.md",
    "manuscript/Q1_MANUSCRIPT.md",
    "manuscript/tables/main_benchmark.csv",
    "manuscript/tables/main_benchmark.md",
    "manuscript/figures/protocol_separated_performance.pdf",
    "manuscript/figures/protocol_separated_performance.png",
    "scripts/build_q1_figures.py",
    "scripts/build_q1_publication_tables.py",
    "scripts/audit_confirmation_outputs.py",
    "scripts/audit_design_null_outputs.py",
    "tests/test_design_null_outputs.py",
    "scripts/prediction_recovery_checks.py",
    "scripts/build_prediction_recovery_kernel.py",
    "tests/test_prediction_recovery.py",
    "docs/PREDICTION_RECOVERY_2026-09-26.md",
    "docs/EXTERNAL_EXECUTION_GATES_2026-09-26.md",
    "findings_2026-08-18_interpretation/experiments/prediction_recovery.results.json",
    "findings_2026-08-18_interpretation/kaggle/prediction_recovery/thesis-frozen-prediction-recovery.py",
    "findings_2026-08-18_interpretation/kaggle/prediction_recovery/build_provenance.json",
    "scripts/audit_motor_schedule.py",
    "scripts/design_aware_permutation.py",
    "scripts/build_design_null_kernel.py",
    "docs/CONFIRMATION_AUDIT_2026-09-25.md",
    "docs/HCP_ACCESS_CHECKLIST.md",
    "findings_2026-08-18_interpretation/experiments/joint_preprocessing_nested.raw.json",
    "findings_2026-08-18_interpretation/experiments/exact_pipeline_null_smoke.raw.json",
    "findings_2026-08-18_interpretation/experiments/confirmation_recovery_audit.results.json",
    "findings_2026-08-18_interpretation/experiments/motor_schedule_audit.raw.json",
    "findings_2026-08-18_interpretation/experiments/design_aware_pipeline_null.raw.json",
    "findings_2026-08-18_interpretation/experiments/design_null_progress.raw.json",
    "findings_2026-08-18_interpretation/experiments/design_null_audit.results.json",
    "findings_2026-08-18_interpretation/kaggle/design_aware_pipeline_null/thesis-design-aware-pipeline-null.py",
    "findings_2026-08-18_interpretation/kaggle/design_aware_pipeline_null/build_provenance.json",
]


LOCAL_INPUTS = {
    "findings_2026-08-18_interpretation/experiments/joint_preprocessing_nested.raw.json",
    "findings_2026-08-18_interpretation/experiments/motor_schedule_audit.raw.json",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("manuscript/artifact_manifest.json"),
    )
    args = parser.parse_args()

    entries = []
    for relative_name in DEFAULT_FILES:
        path = args.root / relative_name
        content = path.read_bytes()
        entries.append(
            {
                "path": relative_name,
                **({"availability": "local input, checksum only"} if relative_name in LOCAL_INPUTS else {}),
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )

    payload = {
        "manifest_version": 1,
        "scope": "lightweight Q1 confirmation and publication package",
        "files": entries,
    }
    output = args.root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {len(entries)} hashes to {output}")


if __name__ == "__main__":
    main()

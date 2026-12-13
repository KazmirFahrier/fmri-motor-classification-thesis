#!/usr/bin/env python3
"""Build a bounded conditional null from the archived exact pipeline implementation."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "findings_2026-08-18_interpretation"


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected one source marker: {old[:70]}")
    return text.replace(old, new, 1)


def build(output: Path) -> None:
    source_path = BASE / "kaggle/exact_pipeline_null/thesis-exact-pipeline-null.py"
    helper_path = ROOT / "scripts/design_aware_permutation.py"
    schedule_path = BASE / "experiments/motor_schedule_audit.raw.json"
    smoke_path = BASE / "experiments/exact_pipeline_null_smoke.raw.json"
    audit_path = BASE / "experiments/confirmation_recovery_audit.results.json"
    source = source_path.read_text()
    helper = helper_path.read_text()
    schedule = json.loads(schedule_path.read_text())
    smoke = json.loads(smoke_path.read_text())
    gate = json.loads(audit_path.read_text())
    if not gate["planned_full_null_numerical_gate_passed"]:
        raise ValueError("Observed pipeline reconstruction did not pass")
    if (schedule["subject_count"], schedule["run_count"], schedule["mirrored_runs"],
        schedule["four_class_event_count"]) != (62, 372, 372, 2976):
        raise ValueError("The complete acquisition schedule has not been validated")
    records = sorted(schedule["four_class_records"],
                     key=lambda r: (r["subject_id"], r["run_id"], r["event_start"]))
    record_hash = digest(json.dumps(records, sort_keys=True, separators=(",", ":")).encode())
    functions = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "permuted_labels"]
    if len(functions) != 1:
        raise ValueError("Could not identify the archived null generator")
    lines = source.splitlines(keepends=True)
    node = functions[0]
    # Inline the tested helper because Kaggle script pushes include only code_file.
    helper = helper.replace("from __future__ import annotations\n", "")
    source = "".join(lines[:node.lineno-1]) + helper + "\n\n" + "".join(lines[node.end_lineno:])
    source = replace_once(source, '"""Selection aware within run permutation null for the final preprocessing search.\n\nThe smoke version uses two permutations. After its observed result reconstructs the\ncorresponding six folds of the joint nested confirmation, only PERMUTATIONS changes to\n200. Every draw repeats inner candidate selection and outer model fitting.\n"""',
        '"""Conditional design preserving null, amended 2026-09-25.\n\n'
        'Preserves condition sets and mirrored repetitions. Observed fitting and\n'
        'candidate selection are unchanged. This does not test the entire exploratory\n'
        'research history or justify a nominal 25 percent null.\n"""')
    source = replace_once(source, "PERMUTATIONS = 2", "PERMUTATIONS = 200")
    source = replace_once(source, "import json\n", "import json\nimport hashlib\n")
    source = replace_once(source,
        "label_draws = permuted_labels(y, records, PERMUTATIONS, PERMUTATION_SEED)",
        f"expected_record_hash = {record_hash!r}\n"
        "canonical_records = sorted(records, key=lambda r: (r['subject_id'], r['run_id'], r['event_start']))\n"
        "record_hash = hashlib.sha256(json.dumps(canonical_records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()\n"
        "if record_hash != expected_record_hash:\n"
        "    raise RuntimeError('Mounted records do not match the 372 verified public run schedules')\n"
        "label_draws = [np.asarray(row, dtype=np.int64) for row in\n"
        "               permuted_labels(y.tolist(), records, PERMUTATIONS, PERMUTATION_SEED)]\n"
        f"expected_observed_folds = {smoke['observed']['fold_scores']!r}\n"
        f"expected_observed_candidates = {smoke['observed']['selected_candidates']!r}")
    source = replace_once(source,
        '    if not np.isfinite(outer_scores[:, fold_position]).all():',
        "    if abs(float(outer_scores[0, fold_position]) - expected_observed_folds[fold_position]) > 1e-12:\n"
        "        raise RuntimeError('Observed fold failed exact archived reconstruction')\n"
        "    if selections[0][fold_position] != expected_observed_candidates[fold_position]:\n"
        "        raise RuntimeError('Observed selected candidate changed')\n"
        "    progress = {'status': 'partial', 'completed_folds': fold_position + 1,\n"
        "                'permutations': PERMUTATIONS,\n"
        "                'scores_by_draw_and_fold': outer_scores[:, :fold_position+1].tolist(),\n"
        "                'selections': [row[:fold_position+1] for row in selections]}\n"
        "    Path('/kaggle/working/design_null_progress.json').write_text(json.dumps(progress, indent=2))\n"
        "    if not np.isfinite(outer_scores[:, fold_position]).all():")
    source = replace_once(source, '"shuffle_unit": "within subject run",',
        '"shuffle_unit": "within subject run condition set with linked mirrored repetitions",\n'
        '        "null_hypothesis": "no within set label information conditional on selected slots and set membership",\n'
        '        "nominal_chance_comparison_valid": False,\n'
        '        "record_sha256": record_hash,\n'
        '        "protocol_library_sha256": hashlib.sha256(protocol_paths[0].read_bytes()).hexdigest(),')
    source = replace_once(source, '"runtime_seconds": float(time.time() - started),',
        '"runtime_seconds": float(time.time() - started),\n'
        '    "observed_reconstruction_passed": True,\n'
        '    "null_fold_scores": outer_scores[1:].tolist(),')
    source = replace_once(source, '/kaggle/working/exact_pipeline_null.json',
                          '/kaggle/working/design_aware_pipeline_null.json')
    ast.parse(source)
    output.mkdir(parents=True, exist_ok=True)
    code_path = output / "thesis-design-aware-pipeline-null.py"
    code_path.write_text(source)
    metadata = json.loads((BASE / "kaggle/exact_pipeline_null/kernel-metadata.json").read_text())
    metadata.update(id="kazmirfahrierniloy/thesis-design-aware-conditional-null",
                    title="Thesis design aware conditional null", code_file=code_path.name)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    provenance = {
        "protocol_amendment": "2026-09-25; after historical smoke outcomes were inspected",
        "code_sha256": digest(code_path.read_bytes()),
        "base_sha256": digest(source_path.read_bytes()),
        "helper_sha256": digest(helper_path.read_bytes()),
        "schedule_sha256": digest(schedule_path.read_bytes()),
        "expected_record_sha256": record_hash,
        "changes": ["conditional label randomization", "200 draws", "record and observed fold guards",
                    "partial fold output and provenance"],
        "unchanged": ["nine candidates", "C=0.0001", "six seed 11 outer folds",
                      "four inner folds", "target run preprocessing", "observed selection and fitting"],
    }
    (output / "build_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)

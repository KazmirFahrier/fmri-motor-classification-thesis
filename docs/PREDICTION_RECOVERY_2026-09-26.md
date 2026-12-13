# Frozen Prediction Recovery

Date: 2026-09-26. Status: Kaggle version 1 running; no recovered prediction result
is claimed yet.

## Purpose

Recover missing event predictions from the archived joint comparison. This is a
bounded reproduction, not a new candidate search. The original nine candidates,
fixed C, preprocessing, tie order, 30 outer folds and four inner folds are retained.
The original experiment file is not edited. The generated kernel instruments it
with guards and exports. Tests compare every original function's syntax tree with
its generated counterpart to detect accidental numerical code changes.

Kernel: `kazmirfahrierniloy/thesis-frozen-prediction-recovery`, version 1.
CPU is configured; the nine existing feature shard outputs are mounted directly.
No large imaging files are downloaded to the local machine. This reproduces fitting
from saved derived features; it does not reproduce raw BOLD extraction.

## Acceptance Gates

1. The record digest must match the independently audited 372 public schedules.
2. Labels must match record class IDs and preprocessed features must be finite.
3. Outer and inner training subjects must be disjoint from validation subjects;
   inner indices must partition only the outer training set.
4. Every outer score must match the archived result within absolute tolerance
   `1e-12`. A mismatch stops the job; do not silently relax tolerance or retune.
5. Export every decision score, prediction, selected candidate, inner candidate
   mean, partition index, record, runtime software version and generated code hash.
6. Independently reconstruct frozen splits, prediction rules, all 30 fold scores,
   aggregate candidate counts and subject means from the exported artifacts.
7. Each of 2,976 events must have exactly one held out prediction per split seed,
   for 14,880 predictions per rule. These are repeated observations, not 14,880
   independent samples.

The outputs include a partial progress JSON, final prediction JSON, and descriptive
audit JSON with confusion matrices, class recalls, macro F1, MCC and balanced accuracy
for each fold, seed, subject and run. Independent and complete run assignment are
kept separate. Later intervals must resample subjects, not events or folds.

## Next Decision

If reproduction fails, diagnose the failed guard and environment before any model
change. If it passes, inspect stable errors versus seed dependent errors and separate
class specific confusion from broad subject failure. These are exploratory diagnostics,
not evidence to exclude difficult participants or select a new winning pipeline.
Any proposed improvement needs a mechanism hypothesis and untouched evaluation data.

## Commands

```bash
python scripts/build_prediction_recovery_kernel.py --output findings_2026-08-18_interpretation/kaggle/prediction_recovery
PYTHONPATH=scripts python -m unittest discover -s tests -p 'test_prediction_recovery.py'
```

The build provenance records hashes of the archived implementation, expected output,
record provenance, verification helper, and generated script. Credentials must remain
outside the repository.

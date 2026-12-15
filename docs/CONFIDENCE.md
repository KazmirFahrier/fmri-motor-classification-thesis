# Selective prediction with D5

Protocol recorded during Kaggle version 1, before inspecting outcomes.
This is exploratory analysis of the same cohort, not external confirmation.

The primary rule keeps seven of eight events per complete run. Rank each
D5 prediction by its smallest signed margin against any competing class.
Use the original pairwise SVM scores except for the forearm versus upper
arm comparison, where the personalized D5 score replaces the original.
Margins are not probabilities and may have different scales. Break ties
by earlier event time. No target labels enter ranking. Predictions never
change. This requires the whole run and is not an online rule.

Compare with full coverage, retaining six, five or four events, and a
secondary rule that defers only the least confident predicted arm by
absolute D5 arm margin, if present. Measure correct and incorrect decisions
deferred, conditional accuracy, class coverage, run order and the 139
original persistent arm errors. A random single deferral per run would
preserve full coverage accuracy in expectation.

Replay all 30 subject folds and check every correctness flag against the
archived D5 results plus exact predictions on run six. Each participant
provides five labeled calibration runs for the remaining run. Only run six
uses exclusively earlier calibration. The five seeds repeat the same
2,976 events, not independent samples. Pool counts across seeds. Resample
62 participants with replacement 20,000 times (seed 20261214), keeping all
their runs and seeds together. Report percentile 95% intervals for retained
accuracy and its paired difference from accuracy on all events. This
contrast measures selection, not improved classification of the same events.

## Reproduction

Run these commands from the repository with authorized Kaggle access to
the private inputs in the metadata. The builder packages the existing
residual transfer replay without external filters or residual fitting.

```sh
python3 scripts/build_confidence.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/confidence
kaggle kernels status kazmirfahrierniloy/thesis-arm-confidence
kaggle kernels output kazmirfahrierniloy/thesis-arm-confidence -p results/confidence
```

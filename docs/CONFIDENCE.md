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

## Results

[Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-confidence)
completed all 30 folds and passed both replay checks.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/confidence.results.json)
include seed scores, counts and paired intervals. No decisions changed.

| Rule | Coverage | Retained accuracy | 95% interval | Correct deferred | Errors deferred |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Full D5 | 100% | 88.92% | 85.50 to 91.64 | 0 | 0 |
| Keep seven | 87.5% | 91.33% | 87.86 to 94.05 | 1340 | 520 |
| Defer one predicted arm | 87.5% | 90.25% | 86.81 to 93.00 | 1480 | 380 |
| Keep six | 75% | 92.83% | 89.34 to 95.53 | 2871 | 849 |
| Keep five | 62.5% | 93.86% | 90.32 to 96.54 | 4502 | 1078 |
| Keep four | 50% | 94.80% | 91.25 to 97.49 | 6178 | 1262 |

Keeping seven gave 11,891 correct out of 13,020 accepted decisions.
The conditional gain was 2.41 percentage points (paired interval 2.07
to 2.75). All five seed estimates exceeded 90% (91.05 to 91.67%),
but the participant interval includes 90%. At full coverage D5 still
gave more correct answers, 13,231 out of 14,880. Secondary rules are
descriptive, not a search for a confirmed operating threshold.

| Group | Full D5 accuracy | Coverage keeping seven | Retained accuracy |
| :--- | ---: | ---: | ---: |
| Forearm | 89.46% | 88.87% | 91.71% |
| Upper arm | 85.94% | 85.78% | 87.84% |
| First run | 84.92% | 87.50% | 87.83% |
| Later runs | 89.72% | 87.50% | 92.03% |
| Sixth run alone | 88.79% | 87.50% | 90.88% |

Equal run coverage leaves a first run gap. Upper arm events were deferred
more often than forearm events. Among the 139 original persistent errors
repeated over five seeds, selection removed 103 correct and 88 incorrect
D5 decisions. Accuracy fell from 264/695 (37.99%) to 161/504 (31.94%).
This subgroup was selected using prior errors and is diagnostic only.
Do not use confidence alone to identify recoverable arm errors. A useful
next test is whether a separate signal can rescue deferred decisions
without changing accepted predictions, evaluated against D5 on all events.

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

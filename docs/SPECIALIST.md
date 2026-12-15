# Specialist for uncertain D5 decisions

Protocol recorded during [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-specialist)
before inspecting results. Exploratory analysis of the same 62 participants.
This is personalized offline decoding with a known task design. It cannot
be applied unchanged to incomplete runs or arbitrary movement orders.

## Decision rule

Replay [D5 confidence](CONFIDENCE.md) unchanged across 30 folds. Route
only the event with the lowest minimum signed margin in each run, breaking
ties by routing the latest. Keep every other prediction unchanged.
The [schedule audit](../scripts/audit_motor_schedule.py) established that
the eight selected events repeat in reverse order. Match position i to
position 7 minus i using zero based chronological positions, never truth.

Fit a separate four class ridge classifier on the same standardized
mean features from the other five labeled runs of this participant.
Center on their 40 calibration events, center indicator targets by 0.25,
and fix the ridge penalty to the mean diagonal of the calibration Gram
matrix. This tests a different classifier, not a new imaging modality.

Primary rule (consensus): add ridge scores across the routed event and
its matching repetition. If the winning class agrees with D5 on that
repetition, use it. Otherwise retain D5. No abstentions.

Secondary comparisons use the matching D5 prediction alone, personal
ridge alone, summed ridge alone, or the matching D5 prediction only if
it fills the unique missing class after counting the other seven D5
predictions against a quota of two per class. Unanimous requires this
last check and agreement of both ridge rules. No threshold search.

## Evaluation

Require all 14,880 decisions across five seeds, unchanged protected
predictions, exact archived correctness and sixth run prediction replay,
and reproduction of the 520 incorrect and 1,340 correct routed decisions.
Strict success requires over 90% overall and zero previously correct
predictions lost. From 13,231 correct, at least 162 net fixes are needed.
Report paired changes, including correct predictions lost, regardless
of whether the target is met. Resample 62 people with replacement 20,000
times, preserving all runs and seeds, for percentile 95% intervals.
The 2,976 events repeat across seeds. Only run six has exclusively earlier
calibration. The 139 original persistent errors are a descriptive subset.

## Results

Version 1 completed all 30 folds and replay checks.
[Aggregate scores and paired intervals](../findings_2026-08-18_interpretation/experiments/specialist.results.json).
All rules covered every event and preserved all seven protected decisions
per run. None exceeded 90% while preserving every correct D5 decision.

| Rule | Overall | Arms | Fixed | Lost | Net |
| :--- | ---: | ---: | ---: | ---: | ---: |
| D5 | 88.92% | 87.70% | 0 | 0 | 0 |
| Primary consensus | 90.75% | 89.60% | 317 | 44 | 273 |
| Mirror alone | 90.98% | 89.70% | 412 | 105 | 307 |
| Personal ridge | 88.11% | 87.04% | 289 | 409 | negative 120 |
| Summed ridge | 89.30% | 88.53% | 361 | 304 | 57 |
| Mirror and count | 90.70% | 89.50% | 268 | 3 | 265 |
| Unanimous | 89.86% | 88.67% | 142 | 2 | 140 |

Primary consensus improved by 1.83 percentage points (paired 95% interval
1.45 to 2.23). Its absolute interval was 87.24% to 93.51%. Mirror alone
had higher observed accuracy, but more than twice as many losses. The
personal classifier alone did not improve D5. The clearest source of
improvement is exploiting the repeated movement design.

The secondary mirror and count rule gained 1.78 points (paired interval
1.51 to 2.08). Its accuracy interval was 87.21% to 93.49%, so this is
not evidence of a population accuracy floor above 90%. Seed scores
ranged from 90.42% to 91.10%. Across seeds 59 participants improved,
three tied and none declined in net correct count. Of 273 changes,
268 fixed mistakes, three introduced mistakes and two remained wrong.
These are repeated decisions, not unique events. Two losses were upper
arm and one forearm. Two occurred in the first run and none in run six.

| Subset | D5 | Consensus | Mirror and count |
| :--- | ---: | ---: | ---: |
| Routed | 72.04% | 86.72% | 86.29% |
| Upper arm | 85.94% | 88.17% | 88.12% |
| Forearm | 89.46% | 91.02% | 90.89% |
| First run | 84.92% | 86.57% | 86.94% |
| Sixth run | 88.79% | 90.60% | 90.48% |
| Original persistent swaps | 37.99% | 45.32% | 44.75% |

Freeze the mirror and count rule as a preservation oriented candidate
for independent confirmation. Do not tune exceptions to the three losses.
Secondary comparisons are descriptive without multiplicity adjustment.
This is neither independent event decoding nor a new external cohort.

## Reproduction

From the repository with authorized access to the private inputs:

```sh
python3 scripts/build_specialist.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/specialist
kaggle kernels status kazmirfahrierniloy/thesis-arm-specialist
kaggle kernels output kazmirfahrierniloy/thesis-arm-specialist -p results/specialist
```

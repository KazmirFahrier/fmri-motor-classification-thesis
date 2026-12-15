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

## Reproduction

From the repository with authorized access to the private inputs:

```sh
python3 scripts/build_specialist.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/specialist
kaggle kernels status kazmirfahrierniloy/thesis-arm-specialist
kaggle kernels output kazmirfahrierniloy/thesis-arm-specialist -p results/specialist
```

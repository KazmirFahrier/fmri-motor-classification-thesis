# Learning arm representations

2026-12-14. Exploratory [Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-representations).
The primary comparison is the five run blend versus [D5](PERSONAL_BOUNDARY.md)
on pooled four class event accuracy. Report arms, both arm recalls, run 1
arms and chronological run 6 separately. No balanced assignment. All
methods preserve the frozen decisions for events predicted as legs.

## Results

Version 1 completed 30 folds on 62 participants. Both archived baselines
passed replay. [Aggregate results](../findings_2026-08-18_interpretation/experiments/representations.results.json).
Percent correct across 2976 events, including 1488 true arm events.

| Rule | Overall | Arms | Forearm recall | Upper arm recall | Overall run 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 86.31 | 82.49 | 85.51 | 79.46 | 85.08 |
| Contrast | 83.21 | 76.28 | 72.28 | 80.27 | 82.86 |
| Identity | 86.32 | 82.51 | 85.08 | 79.95 | 85.00 |
| Specific | 86.28 | 82.43 | 86.37 | 78.49 | 84.96 |
| Blend | 86.36 | 82.58 | 85.43 | 79.73 | 84.96 |
| D5 | 88.92 | 87.70 | 89.46 | 85.94 | 88.79 |
| Blend5 | 88.80 | 87.47 | 89.44 | 85.51 | 88.75 |

Blend5 was numerically below D5 in all five seeds. The overall difference
was −0.11 percentage points (paired 95% interval −0.31 to 0.05).
It corrected 33 decisions and broke 50 across repeated fits compared
with D5. The uncalibrated blend gained 0.05 points versus frozen
(−0.03 to 0.13). Neither establishes improvement or a 90% result.

Contrast fixed 22 of 139 original persistent errors across all five fits
but changed 65 previously always correct events to always wrong. D5 fixed
31 and lost seven. Blend5 fixed 21 and lost four. Keep the prior models.
The results apply to these fixed representations and mixing weights only.

## Fixed protocol

Reuse 30 subject folds, prior inner candidate selection and scaling fit
on training participants. Use standardized spatial features and the
linear Gram matrix divided by feature count. Never use the previously
identified errors as fitting targets. Reproduce frozen event predictions,
D5 correctness and D5 chronological predictions before reporting results.

1. Contrast: learn a 16 dimensional projection of training example
   similarities with supervised contrastive loss. Match the same movement
   across different people, excluding pairs from the same person. Use
   temperature 0.2 and 16 full batch AdamW steps at 0.002. Compare each
   normalized embedding with the two training class centroids.
2. Identity: remove the span of participant mean arm patterns centered
   around the training grand mean. Fit ridge regression on residuals.
   This targets linear participant effects, not all identifying signal.
3. Specific: project away all training participant mean arm patterns,
   including the common direction. Use the same ridge penalty of one.
   This need not isolate every shared physiological component.
4. Blend: average the three signed outputs, then mix 25 percent of that
   score with 75 percent of the frozen arm margin or the D5 margin.
   These coefficients are fixed, not probability weights.

Only D5 and blend5 receive labels from the target participant. Rotate
each of six runs as test against the other five; run 6 is the exclusively
forward comparison. Offline preprocessing uses scan context. Average
seeds before resampling participants 20000 times with seed 20261214.
Intervals are pointwise, conditional on trained models. Gains compare
with frozen except blend5 which compares with D5. Persistent corrections
and losses always refer to the original frozen predictions across all fits.

## Reproduction

Requires authorized access to the private sources in the metadata.
Packaging only is local. Run all fitting and evaluation on Kaggle.

```sh
python3 scripts/build_representations.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/representations
```

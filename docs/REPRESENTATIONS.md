# Learning arm representations

2026-12-14. Exploratory [Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-representations).
The primary comparison is the five run blend versus [D5](PERSONAL_BOUNDARY.md)
on pooled four class event accuracy. Report arms, both arm recalls, run 1
arms and chronological run 6 separately. No balanced assignment. All
methods preserve the frozen decisions for events predicted as legs.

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

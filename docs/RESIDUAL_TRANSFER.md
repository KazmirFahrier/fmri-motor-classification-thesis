# Residual temporal transfer

2026-12-14. [Private Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-residual-transfer)
on the original 62 participants. This is not external validation.
The primary rule is learned versus [D5](PERSONAL_BOUNDARY.md). Assess pooled
four class accuracy above 90 percent, paired improvement in arm discrimination
and zero regressions relative to D5 as separate requirements. A regression
is any D5 correct decision made incorrect, including in just one seed.

## Results

Version 1 completed all 30 folds. The frozen and D5 controls passed.
[Aggregate results and fold choices](../findings_2026-08-18_interpretation/experiments/residual_transfer.results.json).
Nonzero counts folds using extra information. Corrections and losses
are relative to D5 across 14880 repeated decisions on 2976 events.

| Rule | Overall % | Arms % | Run 6 overall % | Nonzero | Corrected | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D5 | 88.92 | 87.70 | 88.79 | 0 | 0 | 0 |
| Learned | 88.84 | 87.54 | 88.67 | 23 | 29 | 41 |
| Protected | 88.89 | 87.65 | 88.75 | 6 | 0 | 4 |
| Shuffled | 88.89 | 87.65 | 88.71 | 23 | 36 | 40 |
| Fixed | 88.87 | 87.61 | 88.71 | 30 | 49 | 56 |

Learned minus D5 was −0.08 percentage points overall (95% interval
−0.23 to 0.06) and −0.16 for arms (−0.46 to 0.12). Four of five seed
averages fell. Upper arm recall moved from 85.94% to 85.97%, forearm
recall from 89.46% to 89.11%. The 41 losses affected 36 distinct events,
including 15 previously correct in all fits. No rule consistently
recovered an event that D5 missed in all fits. Of 139 original persistent
swaps, learned recovered 30 consistently versus 31 for D5.

The protected rule selected zero in 24 folds but still lost predictions
on four distinct events. Inner preservation did not generalize. Retain D5;
the residual avoided the large degradation from replacing the temporal
mean but did not improve performance or meet the preservation criterion.

## Protocol

Reuse the [external filters](EXTERNAL_TRANSFER.md) trained on two auxiliary
cohorts. Keep the original temporal mean, D5 alignment, calibrated margin
and predicted arm gate. Remove the mean from the eight external temporal
weights and normalize to unit length. This separates the additional temporal
contrast from the constant direction, not necessarily their measured signals.
Use a similarly centered shuffled source control.

For each target run use the other five labeled runs as in D5. On the
20 calibration arm events, fit ridge regression of centered D5 margin
residuals (signed target minus fitted margin) on centered extra features.
The penalty is the mean diagonal of their Gram matrix. Only add this
predicted correction to the arm margin. This uses fitted calibration
residuals, not labels from the test run.

Keep the existing spatial candidate selected within each outer training
set. Within that set, split participants in two using alternating sorted IDs,
swap halves and refit standardization, SVM and D5 to generate inner validation
predictions. These inner predictions share the previously selected candidate.
Choose a residual weight from 0, 0.125, 0.25, 0.5 and 1 by maximizing
corrections minus regressions across both halves. Resolve ties toward zero.
Protected selection also rejects any weight with an inner regression.
Controls are a fixed 0.5 weight and learned weight on shuffled source labels.
No outer test outcomes enter weight selection. Only run 6 uses entirely
earlier calibration runs. All measures are offline with scan context.

Replay the frozen classifier and archived D5 correct counts, plus exact
chronological predictions. Average over five seeds before bootstrapping
participants 20000 times, seed 20261214. Intervals are pointwise and
conditional on the fitted models. Decision counts include repeated fits.
The fixed field counts original persistent swaps corrected in all fits;
it does not count incremental recoveries over D5.

## Replay

Use the archived Kaggle inputs in the metadata. Local packaging only:

```sh
python3 scripts/build_residual_transfer.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/residual_transfer
```

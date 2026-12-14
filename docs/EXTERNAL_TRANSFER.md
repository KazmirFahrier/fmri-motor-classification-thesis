# External temporal pretraining

2026-12-14. [Source training](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-external-filters)
and [target transfer](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-transfer).
Exploratory transfer to [ds004044](https://www.nature.com/articles/s41597-022-01644-4),
not external testing. The [external confirmation gates](EXTERNAL_EXECUTION_GATES_2026-09-26.md)
are unchanged. No HCP data or substituted arm labels.

## Sources

* [ds000114](https://openfmri.org/dataset/ds000114/): Gorgolewski et al.,
  [test and retest](https://pmc.ncbi.nlm.nih.gov/articles/PMC3641991/).
  Finger, foot and lip movements, ten participants, 20 scans, 300 blocks.
* [ds005366](https://www.nature.com/articles/s41597-025-05134-1):
  [OpenNeuro release](https://openneuro.org/datasets/ds005366/versions/2.0.0).
  Motor3Class only, first sorted run per eligible participant. Movement,
  imagery and rest, 14 participants, 14 scans, 420 blocks. Not the full
  collection. The task does not separate forearm from upper arm.

[Learned filters and ordered source digest](../findings_2026-08-18_interpretation/experiments/external_filters.results.json).
Use public OpenNeuro S3 files. Sample every third voxel per axis and
retain variable high intensity voxels. Standardize within scan, subtract
the spatial mean per frame and center across events per lag. Interpolate
at 6 through 20 seconds in two second steps. Accumulate spatial inner
products across lags for condition means and total scatter, normalize
by total trace and average equally over people within each cohort.
For pooled pretraining average cohort scatters equally. Use the leading
generalized eigenvector of between condition versus total scatter plus
0.1 times identity. Also fit one shuffled label control within scans.
The latter is a diagnostic, not a permutation test. No source anatomical
or class correspondence is assumed. Timing, fixed task order, motion and
scanner effects could drive the source directions. No source performance
claim is made. This is linear temporal representation transfer only.

## Findings

Both Kaggle jobs completed version 1. Frozen predictions and D5 controls
passed on 30 folds, 62 people, 372 runs and 2976 target events.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/external_transfer.results.json).
These are pooled percentages on the target cohort. D5 uses five labeled
runs; the other rows above D5 use no target participant labels.

| Temporal weights | Overall | Arms | Forearm | Upper arm | Overall run 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original mean | 86.31 | 82.49 | 85.51 | 79.46 | 85.08 |
| ds000114 | 69.74 | 73.76 | 78.15 | 69.38 | 71.98 |
| ds005366 | 59.13 | 63.63 | 68.95 | 58.31 | 60.16 |
| Pooled source | 66.16 | 71.05 | 75.78 | 66.32 | 69.23 |
| Shuffled control | 86.33 | 82.63 | 85.75 | 79.52 | 85.32 |
| D5 original | 88.92 | 87.70 | 89.46 | 85.94 | 88.79 |
| D5 pooled source | 68.70 | 76.12 | 78.76 | 73.47 | 70.52 |
| D5 shuffled control | 88.95 | 87.88 | 89.60 | 86.16 | 88.91 |

Pooled transfer changed arm accuracy by −11.44 percentage points
(95% interval −13.80 to −8.99) and overall accuracy by −20.15 points
(−22.18 to −18.09). Under D5 the arm change was −11.59 points
(−13.87 to −9.38). It fixed 56 of the 139 original persistent errors
across every fit, but relative to D5 it corrected 788 decisions and lost
3797 across repeated fits. Those decisions are not independent events.

The pooled filter contrasts early with late samples, whereas the shuffled
filter has positive weights throughout. The learned contrast may suppress
sustained responses or capture source timing. This comparison does not
isolate the cause. Do not select the shuffled control as a winner or
infer that all external pretraining fails. Retain the original window and
D5. Future transfer should preserve the mean rather than replace it.

## Target evaluation

Freeze all temporal weights before target scoring. Reuse the original
30 subject splits, their selected spatial candidates and the same run
centering and detrending, replacing the eight sample mean with each
projection before training the four class SVM. No target weight search.
Compare pooled versus mean on arm accuracy and four class accuracy.
Secondary comparisons include each source alone, the shuffled control,
and the [D5 procedure](PERSONAL_BOUNDARY.md) on pooled, mean and shuffled
features. D5 uses five other labeled runs per participant. Report run 6
separately for a chronological comparison. Never compare a personalized
result to an uncalibrated control as if the difference were from transfer.
Require frozen predictions, D5 correct counts and chronological D5
predictions to replay. Use 20000 paired participant bootstrap draws after
averaging seeds, seed 20261214. Intervals are exploratory and pointwise.

## Replay

Use private kernels with the metadata sources. Run the source kernel to
completion before pushing the target. Local packaging does not fit models.

```sh
base=findings_2026-08-18_interpretation/kaggle/transfer
kaggle kernels push -p "$base/source"
python3 scripts/build_external_transfer.py
kaggle kernels push -p "$base/target"
```

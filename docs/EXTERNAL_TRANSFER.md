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

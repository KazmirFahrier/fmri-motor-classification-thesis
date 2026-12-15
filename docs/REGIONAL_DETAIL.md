# Regional detail and session replication

Exploratory protocol recorded before inspecting the results of
[regional detail](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-regional-detail)
and [session retest](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-detail-retest).
The D5 reference already uses voxel patterns averaged over time. Pooling
a parcel to one value is a diagnostic control, not the original D5 input.

## Arm tests

Use the six archived [motor parcels](ARM_GEOMETRY.md) with the same fixed
32 cubed grid, smoothing, eight samples and run preprocessing. Compare
one mean per parcel, the full parcel time course, a temporal mean voxel
map, eight voxel maps, and first spatial differences between adjacent
voxels within the parcel. Differences do not measure cortical boundaries
directly. Compare the time course to the mean, and the eight maps and
gradients to the single map. Use centered linear ridge with penalty equal
to mean centered Gram diagonal and targets +1 forearm, −1 upper arm.

Each participant supplies five labeled runs for a sixth, rotating the
held out run. Predict every event before scoring the true arm subset.
Average signed scores over six parcels. Compare equal averaging over
30 regional feature models with personal weights proportional to
max(0, 1 minus mean squared prediction error) obtained by leaving out
each of the five calibration runs in turn. Use equal weights if all zero.
No target run labels enter selection. Only run six uses earlier runs alone.

For the four class test add one quarter of each regional score to the
original D5 arm margin only when D5 predicts an arm. Personal weighting
is the main comparison. Report fixes, losses and participant intervals,
not just net accuracy. Preserve the original complete run specialist.
The binary analysis has 1,488 events; D5 has 2,976 across five seeds.
Bootstrap people 20,000 times. Descriptive intervals are not adjusted for
multiple testing. Do not tune to observed winners.

## Internal outcomes

[Version 2 aggregate results](../findings_2026-08-18_interpretation/experiments/regional_detail.results.json).
Version 2 corrected the atlas variable collision in version 1. All 30
folds and 62 regional inputs passed. The binary column assumes a true
arm event. The four class columns do not. Fixes and losses are relative
to D5 across five seeds, not distinct events.

| Evidence | Binary arm test | Four class overall | On true arms | Fixed | Lost |
| :--- | ---: | ---: | ---: | ---: | ---: |
| D5 alone | n/a | 88.92% | 87.70% | 0 | 0 |
| Parcel mean | 63.44% | 88.95% | 87.77% | 65 | 60 |
| Parcel time course | 67.41% | 88.89% | 87.65% | 75 | 79 |
| Voxel map | 81.05% | 89.20% | 88.27% | 104 | 62 |
| Eight voxel maps | 79.84% | 89.19% | 88.24% | 95 | 55 |
| Spatial gradients | 81.12% | 89.23% | 88.32% | 94 | 48 |
| Equal weights | 79.84% | 89.13% | 88.13% | 81 | 49 |
| Personal weights | 82.26% | 89.25% | 88.37% | 102 | 52 |

In the binary test a spatial map gained 17.61 percentage points over
the parcel mean (paired 95% interval 13.91 to 21.24). A parcel time
course gained 3.97 points over the mean (0.74 to 7.19). After preserving
voxel detail, neither eight maps (−1.21 points, −3.02 to 0.60) nor
gradients (+0.07, −1.21 to 1.34) clearly exceeded one map. Left
postcentral gradients scored 83.67% in isolation; this is descriptive,
not evidence for selecting one region. Personal versus equal weighting
gained 2.42 points (1.01 to 4.03) in the binary comparison.

Adding personal evidence to D5 gained 0.34 points overall (0.09 to 0.57)
and 0.67 on true arms (0.19 to 1.14). Forearm rose from 89.46% to
90.11% (45 fixes and 21 losses); upper arm rose from 85.94% to 86.64%
(57 fixes and 31 losses). On run six alone the overall change was
+0.40 points (−0.08 to 0.89). These repeated cohort results do not
establish prospective improvement. D5 already preserves spatial detail.
The large binary gain over pooling is not a gain over D5. Do not add
these effects to the frozen 90.70% specialist; no joint test was run.

## External scope

The [ds000114 description](https://www.openfmri.org/dataset/ds000114/)
lists finger, foot and lip actions, not the thesis movements. This is a
separate feature comparison using ten people previously used for
[filter exploration](EXTERNAL_TRANSFER.md), not untouched external
confirmation. Fit on session one and score session two within each person.
The three classes and identical order are preserved. Compare an order
lookup, coarse spatial cell means, cell time courses, voxel maps,
voxel time courses and adjacent voxel differences. Sample every third
voxel using header affines, not full registration. Use a training mask,
unlabeled session standardization, 6 through 20 seconds after onset,
three class ridge and 20,000 paired participant draws. No task order
enters ridge but order confounding remains possible. No labels are
substituted. The [exact external criteria](EXTERNAL_CONFIRMATION.md)
remain unmet.

### Retest results

[Version 1 aggregate results](../findings_2026-08-18_interpretation/experiments/detail_retest.results.json).
All ten session pairs completed, 150 test blocks. Nominal three class
chance is 33.33%. Coarse means scored 40.67%, coarse curves 42.67%,
voxel maps 44.00%, eight voxel maps 48.00% and gradients 41.33%.
Eight maps versus one gained 4.00 points (paired 95% interval −4.67 to
+12.67). This does not establish a benefit. Looking up the training label
by block position alone scored 100% because the schedule is fixed.
Order is not an imaging result. Do not use this task as confirmation of
arm specificity or claim timing independent movement decoding.

## Reproduction

Use the verified historical atlas and authorized private inputs for the
regional study. The second job reads public scans directly from S3.

```sh
python3 scripts/build_regional_detail.py "$ARCHIVED_ATLAS_PATH" "$PRIVATE_STAGE"
kaggle kernels push -p "$PRIVATE_STAGE"
python3 scripts/build_detail_retest.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/detail_retest
kaggle kernels output kazmirfahrierniloy/thesis-regional-detail -p results/regional
kaggle kernels output kazmirfahrierniloy/thesis-detail-retest -p results/retest
```

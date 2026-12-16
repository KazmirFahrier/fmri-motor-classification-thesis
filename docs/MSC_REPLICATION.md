# External motor feature comparison

Protocol frozen on 2026-12-15 before submitting the [Kaggle run](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-msc-replication).
This is independent data for two component tests. It cannot replicate the
joint or veto accuracy. No hand is relabeled as an arm, and no event
pair is inferred from a target label. No external hyperparameter search.

## Eligibility

The [Midnight Scan Club](https://doi.org/10.18112/openneuro.ds000224.v1.0.4)
provides ten participants, repeated scans and five motor labels. Example
schedules from different sessions showed variable order. We did not
identify an independent four class mirrored cohort in searches of
OpenNeuro, indexed publications, Zenodo, Figshare and OSF for whole body
somatotopy, elbow, shoulder, upper arm, forearm and lower limb movement
fMRI. The [CAST release](https://s3.amazonaws.com/openneuro.org/ds002766/README)
describes hand, foot and tongue tasks with two participants also in MSC.
Do not pool them as independent. See [earlier screening](JOINT_VALIDATION.md).

## Amendment before scoring

Version 1 stopped on the schedule assertion before any predictions.
The [event audit](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-msc-schedule)
checked 100 expected files. Session 06 had one missing motor run and
one with three tongue and one left foot blocks. Version 2 excludes
session 06 uniformly for all ten participants. Training remains 01
through 05. Test 07 through 10 only (40 blocks each, 400 total).
No imputation, relabeling, participant selection or score based changes.
This supersedes the original session counts below. The complete
original 100 scan design was not feasible.

## Original fixed experiment

Use run 01 in functional sessions 01 to 10 of each MSC participant.
Train ridge on sessions 01 to 05 (50 blocks), evaluate on 06 to 10
(50 blocks). Require two of each label per scan: left hand, right hand,
left foot, right foot, tongue. Check timing and finite data. No filtering
based on performance. All predictions are personal and offline.

Read raw NIfTI images, sample every second voxel on the first training
grid via header affines, and retain first scan mean intensity above
one quarter of its 99th percentile. Standardize each scan over time.
Interpolate at 6 through 20 seconds in two second steps. Remove an
intercept and linear onset trend across blocks separately at each lag.
Center on training data and set ridge penalty to mean training Gram
diagonal. This is not motion correction or full registration.

1. Compare the temporal mean map to averaging those same features in
   spatial cells of three sampled voxels per axis.
2. Compare the map decoder to revising only the smallest top two score
   gap per scan when the other nine predictions uniquely identify the
   missing class under the quota. No mirrored repetition is assumed.

Use all 1,024 participant sign patterns on paired net correct counts,
two sided, with Holm adjustment for these two contrasts. Report 50,000
participant bootstrap percentile intervals (seed 20261215) and all
fixes and losses. Secondary: concatenate eight maps, use only ordinal
position majority from training, or use only interpolated whole volume
RMS frame changes. The latter is a nuisance proxy, not limb tracking.
Fixed event balance gives 20% nominal chance, not a permutation test.

## Reproduction

```sh
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/msc_replication
kaggle kernels output kazmirfahrierniloy/thesis-msc-replication -p results/msc
```

This data was obtained from the OpenNeuro database. Its accession number is ds000224.
See Gordon et al., Precision Functional Mapping of Individual Human Brains (2017).

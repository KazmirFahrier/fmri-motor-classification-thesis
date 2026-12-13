# What stayed stable in mistaken arm events?

Exploratory audit, 2026-12-12. [Matched data](MATCHED_ARM_PAIRS.md) and
[aggregate results](../findings_2026-08-18_interpretation/experiments/arm_specificity.results.json).
No changes to the classifier or exclusions. These raw scans are different
representations of the same events used by the denoised classifier.
This is neither independent confirmation nor a classifier attribution map.

## Observations

All 67 pairs across 40 people compare a persistent swap to a consistently
correct repetition. Each person has equal weight. Positive evidence means
the spatial pattern points toward the instructed movement on the group
forearm versus upper arm contrast. Evidence is a signed cosine, not accuracy.

| Region | Stability error vs correct | Evidence error vs correct | Evidence difference and 95% interval |
| --- | --- | --- | --- |
| All labeled cortex | 0.288 vs 0.162 | 0.011 vs 0.064 | -0.053 (-0.083 to -0.024) |
| Sensorimotor | 0.446 vs 0.339 | 0.033 vs 0.083 | -0.050 (-0.1004 to 0.0005) |
| Visual | 0.230 vs 0.128 | 0.018 vs 0.030 | -0.012 (-0.056 to 0.029) |
| Remaining labeled cortex | 0.266 vs 0.127 | 0.001 vs 0.062 | -0.061 (-0.095 to -0.028) |

Across labeled cortex the sign favored the instructed movement in 33 of 67
errors and 55 of 67 correct repetitions. Correlation between the two halves
was decomposed into the product of their projections onto the unit movement
contrast and the dot product of the orthogonal remainders. The excess of
0.126 comprised -0.002 along the contrast and +0.128 elsewhere. A single
direction captures little of a high dimensional map by construction. Other
directions may carry movement information. Neither visual distraction nor
a specific nuisance source is established. Sensor minus visual evidence
difference was uncertain. Discarding all other cortex is poorly motivated.

The cortical evidence deficit was larger in 22 run 1 pairs than 45 later
pairs (interaction -0.077, interval -0.135 to -0.020). Among eight people
contributing both, the interaction was -0.033 (-0.134 to 0.064).
Sensorimotor templates from the same person's other selected runs showed
no clear deficit in 43 pairs from 17 people. Both findings need unselected runs.

## Method

Use an empty map cache on replay. Requires the matched image outputs,
NumPy, SciPy, nibabel and SimpleITK 2.5.8. From the investigation directory:

```sh
curl -fsSL --retry 2 --output 'status_2026-12-12_pairs/#1' 'https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_{atlas-HOCPA_dseg.tsv,res-02_atlas-HOCPA_desc-th25_dseg.nii.gz,res-02_desc-brain_T1w.nii.gz}'
PYTHONPATH=status_2026-12-12_pairs/tools OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 /Users/USER/miniconda3/bin/python3 ../Thesis/scripts/map_arm_specificity.py status_2026-12-12_pairs status_2026-09-25_schedule_audit/events
/Users/USER/miniconda3/bin/python3 ../Thesis/scripts/audit_arm_specificity.py status_2026-12-12_pairs status_2026-12-12_prediction_recovery/prediction_recovery.json status_2026-09-25_schedule_audit/events
```

TemplateFlow MNI152NLin6Asym brain T1 and Harvard Oxford HOCPA threshold 25.
Labels 7,17,26 define sensorimotor and 22,23,24,32,36,47,48 visual.
All other positive labels form the remainder. Coverage in at least 90% of
runs was required without labels of movement or predictions. After the
prior bright voxel mask proved too sparse for registration, use the largest
opened, filled component above 18% of the reference 99th percentile after
smoothing. Register reference TR index 112 by affine mutual information.
Brain mask Dice ranged 0.783 to 0.929, median 0.865. This checks global
overlap only. Local susceptibility and anatomical mismatch remain possible.

Sample at 4 mm with the previous motion traces, remove motion, drift and
intercept, scale by temporal SD and average offsets 3 through 6 and 7 through
10 separately. Apply mask normalized smoothing (2.5 mm sigma), resample
and spatially center each region. Coherence is half correlation. For group
templates average occurrences and runs within participant then average
other participants equally. No target participant contributes to their group
contrast. Selection of scans by model outcome still conditions all results.
Sensorimotor leg contrast sign agreed for 85.1% of 248 leg events, a diagnostic
check only. Personal templates exclude the target run.

Summary arrays give error, correct, difference, percentile limits from
20,000 participant resamples with fixed templates and seed 20261212, and
count with positive difference. Controls use early vs late. Projection omits
event normalization. Shared compares arms against legs. Residual removes
the shared axis from the contrast. Margin slopes regress paired mean signed
frozen SVM margin changes on regional evidence changes and order, with equal
participant weights. Rows are sensor, visual, other, each estimate and limits.
All three intervals span zero. Intervals do not adjust for exploration,
template uncertainty or shared model fits.

Next test the frozen model directly on its original inputs with training
derived regional replacements and matched size controls. Include unselected
runs, report correct decisions lost as well as errors rescued, and keep all
model choices frozen.

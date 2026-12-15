# Arm representation and personal contrast

Protocol recorded during [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-geometry)
before reading outcomes. Exploratory follow up to the [matched error
study](CORRELATED_ERRORS.md), not external confirmation.

## Regional specificity and representation

Use original D5 correctness across 30 folds. In the same 21 eligible
participants compare double errors with double correct pairs within
person and instructed movement. Weight all eligible movements equally
within person, preserving the original five seed decisions. Fix the
diagnostic grid at 32 cubed with native smoothing sigma 1.4, run centering
and linear detrending. This grid is the same across all decisions; it
is not an independent data sample.

Use [existing registration](MOTOR_NETWORKS.md) and Harvard Oxford atlas
parcels for precentral, postcentral and supplementary motor areas on both
sides. Check spatial Pearson correlation against the participant's other
five run templates for the instructed and competing arm class. Compare
the difference (separation) and the direct similarity of repetitions.
Less separation is not by itself collapse. A positive error separation
would still favor the intended movement on average, while a negative
value would favor its rival. Correlation is not neural causation.
Small parcels and approximate alignment limit interpretation. Regional
intervals are descriptive and unadjusted for multiple comparisons.

## Personal contrast

Separately apply a fixed contrast to D5 before any specialist changes.
For arm predictions, project the standardized event relative to the
midpoint of the two personal arm centroids onto their difference.
Normalize so the forearm centroid gives +1 and upper arm gives −1.
Add one quarter of that score to D5's signed arm margin. No target run
labels, atlas information, matched error selection or threshold search
enter the adjustment. Keep the original leg predictions. Compare full
coverage accuracy and count correct predictions lost and errors fixed.
Use 20,000 paired participant resamples throughout. Compare with original
D5, not the design constrained specialist.

## Findings

[Version 4](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-geometry)
completed 30 folds and verified maps for 62 people. Versions 1 to 3
stopped during atlas selection or digest verification. The final job
used the archived atlas matching the original registration checksum.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/arm_geometry.results.json).

Separation is intended minus competing template correlation, not
accuracy. The matched subset comprises 21 people.

| Region | Both correct | Both wrong | Difference and 95% interval |
| :--- | ---: | ---: | ---: |
| Whole grid | 0.233 | 0.015 | −0.218 [−0.317, −0.125] |
| Left precentral | 0.164 | 0.030 | −0.133 [−0.264, −0.031] |
| Right precentral | 0.170 | 0.018 | −0.152 [−0.291, −0.035] |
| Left postcentral | 0.209 | 0.066 | −0.143 [−0.300, −0.022] |
| Right postcentral | 0.203 | 0.070 | −0.133 [−0.328, 0.010] |
| Left supplementary motor | 0.163 | 0.008 | −0.155 [−0.300, −0.018] |
| Right supplementary motor | 0.238 | −0.003 | −0.241 [−0.463, −0.041] |

The whole grid error estimate spans zero (−0.063 to 0.097). This
suggests reduced discrimination, not consistent reversal or proven
collapse. Direct repetition similarity contrasts all include zero.
The right supplementary motor region had the largest observed loss
but was small (minimum 26 voxels) and was not tested against other
regions. These comparisons cannot identify a causal region.

The fixed personal contrast moved D5 from 88.92% to 89.06% overall
(paired change +0.14 points, interval −0.19 to +0.45). It fixed 130
and lost 109 correct decisions across five seeds. Arm accuracy moved
from 87.70% to 87.98%, forearm from 89.46% to 89.89% and upper arm
from 85.94% to 86.08%. Keep D5 unchanged. The adjustment was not
combined with the 90.70% specialist.

## Reproduction

Requires the private input kernels and dataset. Kaggle retrieves the
public image headers used for the archived atlas transforms.

```sh
python3 scripts/build_arm_geometry.py "$ARCHIVED_ATLAS_PATH" "$PRIVATE_STAGE"
kaggle kernels push -p "$PRIVATE_STAGE"
kaggle kernels status kazmirfahrierniloy/thesis-arm-geometry
kaggle kernels output kazmirfahrierniloy/thesis-arm-geometry -p results/geometry
```

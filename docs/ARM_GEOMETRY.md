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

## Reproduction

Requires the private input kernels and dataset. Kaggle retrieves the
public image headers used for the archived atlas transforms.

```sh
python3 scripts/build_arm_geometry.py "$ARCHIVED_ATLAS_PATH" "$PRIVATE_STAGE"
kaggle kernels push -p "$PRIVATE_STAGE"
kaggle kernels status kazmirfahrierniloy/thesis-arm-geometry
kaggle kernels output kazmirfahrierniloy/thesis-arm-geometry -p results/geometry
```

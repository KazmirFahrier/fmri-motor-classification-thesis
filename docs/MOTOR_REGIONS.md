# Regional patterns in 26 matched arm errors

2026-12-13. [Kaggle version 2](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-motor-regions)
completed. [Analysis](../findings_2026-08-18_interpretation/kaggle/motor_regions/regions.py)
and [aggregate estimates](../findings_2026-08-18_interpretation/experiments/motor_regions.results.json).

No clear evidence emerged that the [26 errors](EXECUTION_VARIABILITY.md)
recruited different broad motor regions from correct repetitions of the
same instructed movement in the same scan. This is not an equivalence test.

| Region | Mean response difference, error minus correct (95% interval) | Extra pattern distance versus correct pairs (95% interval) |
| --- | ---: | ---: |
| Left precentral | 0.007 [−0.059, 0.073] | 0.042 [−0.130, 0.214] |
| Left postcentral | 0.006 [−0.073, 0.086] | 0.032 [−0.164, 0.229] |
| Left supplementary motor | 0.010 [−0.060, 0.081] | 0.015 [−0.198, 0.228] |
| Right precentral | 0.023 [−0.052, 0.098] | 0.060 [−0.136, 0.255] |
| Right postcentral | 0.024 [−0.053, 0.101] | 0.083 [−0.102, 0.268] |
| Right supplementary motor | 0.063 [−0.037, 0.164] | −0.071 [−0.304, 0.162] |
| Visual comparison | 0.018 [−0.051, 0.087] | 0.042 [−0.148, 0.231] |

No region showed a clear shift toward the other arm movement either.
Neither absolute response changes nor spatial distances clearly exceeded
those in 36 correct pairs or the other 41 discordant pairs. Controls come
from selected scans and need not match the target participants or movement.

## Methods

Use the private aligned maps and paired_events.json from the
[regional audit](ARM_SPECIFICITY.md) and private selective audit output.
Push the linked script with its adjacent metadata on Kaggle. Keep individual
outputs private. All 62 maps passed shape and finite checks. Atlas coverage
was at least 94.9% in each motor region; whole brain Dice ranged from
0.783 to 0.929. Coverage does not establish precise functional alignment.

Average both response halves (6 through 20 seconds) on the 4 mm grid.
Use Harvard Oxford labels 7, 17 and 26 split at world x zero, excluding the
midline. Responses are standardized residuals, not percent signal changes
or task versus rest estimates. Distance is one minus spatial correlation.
Opposite similarity uses the mean pattern of the two other arm events in
the scan. Controls use earlier minus later. Average within person first;
22 participants contributed target pairs. Bootstrap participants jointly
across groups 20000 times, seed 20261213. Intervals use the 95th percentile
of maximum absolute standardized bootstrap deviation across seven regions
per contrast, not across all analyses. Small samples, broad anatomical
parcels and smoothing limit sensitivity to local changes. Neither actual
limb execution nor individual muscle recruitment can be inferred.
Retain the decoder and all events.

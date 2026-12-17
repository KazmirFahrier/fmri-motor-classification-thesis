# S1200 schedule transfer results

Private Kaggle version 7 completed all 100 feature sets and both outcomes.
The [protocol](S1200_TRANSFER.md) and analysis were frozen at
[e4d6e2f](https://github.com/KazmirFahrier/fmri-motor-classification-thesis/commit/e4d6e2f49660d86d34e2b4769691df66e91f5f3a).
Each direction used only its source schedule in 60 development participants.
The same 40 unseen participants supplied the opposite schedule for testing.
LR to RL means train on LR and test on RL. Means weight directions equally.
Run centering subtracts the mean across all ten unlabeled block maps in
the target run. This is offline adaptation, not online prediction.

## Primary outcome

Five movement classes, 400 predictions per direction. Accuracy in percent
equals balanced accuracy here. Intervals resample participants, not blocks.

| Input | LR to RL | RL to LR | Mean | 95% interval |
| :--- | ---: | ---: | ---: | :--- |
| Raw | 76.00 | 74.50 | 75.25 | 71.00 to 79.50 |
| Run centered | 83.00 | 83.50 | 83.25 | 79.38 to 87.00 |
| Centered and detrended | 84.50 | 83.25 | 83.88 | 80.13 to 87.50 |
| Smoothing selector | 83.00 | 83.50 | 83.25 | 79.38 to 87.00 |
| Position only | 10.00 | 10.00 | 10.00 | 10.00 to 10.00 |
| Timing only | 10.00 | 20.00 | 15.00 | 15.00 to 15.00 |
| Motion only | 19.75 | 21.25 | 20.50 | 18.13 to 22.88 |

Centering added 28 and 36 correct predictions respectively (602 to 666
of 800 overall). The paired gain of 8.00 percentage points met all criteria:
both directions positive, marginal 95% interval 5.50 to 10.375 points,
simultaneous 97.5% interval 5.125 to 10.75 points, centered bootstrap
p = 1/20001 and Holm adjusted p = 2/20001 (20,000 draws).
These tests concern the gain, not performance against chance.

## Secondary outcome

Four limb classes without tongue, 320 predictions per direction.
The following results are descriptive.

| Input | LR to RL | RL to LR | Mean | 95% interval |
| :--- | ---: | ---: | ---: | :--- |
| Raw | 76.56 | 77.81 | 77.19 | 72.50 to 81.56 |
| Run centered | 82.81 | 86.88 | 84.84 | 81.09 to 88.44 |
| Centered and detrended | 84.69 | 87.19 | 85.94 | 82.50 to 89.22 |
| Smoothing selector | 82.81 | 86.88 | 84.84 | 81.09 to 88.44 |
| Position only | 12.50 | 0.00 | 6.25 | 6.25 to 6.25 |
| Timing only | 6.88 | 25.00 | 15.94 | 15.00 to 16.88 |
| Motion only | 25.63 | 26.25 | 25.94 | 23.75 to 28.28 |

Centering added 7.65625 points (paired 95% interval 5.15625 to 10.00).
For both outcomes and both directions, the smoothing selector chose
the unsmoothed run representation with C = 0.01. The gain was zero
with no variation, so no smoothing test was defined. This does not
establish equivalence for fixed nonzero widths. Detrending was not a
primary contrast and did not improve both directions on five classes.

## Scope

The centering gain applies to these fitted models and two fixed schedules.
Neither training variation nor new schedules enter the intervals. Timing
and motion controls alone did not approach imaging accuracy, but order and
acquisition direction remain linked. This is not the original task null,
a replication of forearm versus upper arm labels, or a second independent
cohort if the same people are later analyzed in the 2025 release.
Source: version 7 aggregate summaries and selected feature fields. Individual
predictions remain private.

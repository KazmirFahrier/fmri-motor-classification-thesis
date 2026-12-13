# Calibration efficiency

[Private Kaggle run](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-calibration-efficiency).
Exploratory analysis on the same 62 participants. Reuse the
[functional alignment](FUNCTIONAL_ALIGNMENT.md) representation, arm gate,
patches, penalty and simple calibration control. No parameter selection.

## Results

Version 1 completed all 30 folds and reproduced the archived predictions.
[Kaggle summary](../findings_2026-08-18_interpretation/experiments/calibration_efficiency.results.json).

| Labeled runs | Upper arm recall | Forearm recall | Arm accuracy | Overall |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 79.46% | 85.51% | 82.49% | 86.31% |
| One | 82.74% | 85.86% | 84.30% | 87.22% |
| Two | 83.75% | 86.32% | 85.03% | 87.58% |
| Five | 84.81% | 86.69% | 85.75% | 87.94% |

Across all choices two runs trailed five by 1.06 points of upper arm
recall (95% interval 0.62 to 1.52), within the planning tolerance. One
trailed by 2.07 points (1.35 to 2.83). Two runs of simple calibration
gave 80.50% upper arm recall versus 83.75% with alignment.

On runs 3 through 6 the first two labeled runs gave 83.91% upper arm
recall versus 81.41% frozen (gain 2.50 points, interval 0.77 to 4.27).
On run 6 alone, first two versus first five gave 82.58% versus 85.32%,
a gap of 2.74 points (0.65 to 5.16). Use two as a lower burden option,
without claiming prospective equivalence to five.

## Comparison rules

Primary endpoint is upper arm recall relative to five labeled runs. For
planning, call a budget close enough if the lower endpoint of the paired
95% participant bootstrap interval is at least negative two percentage
points. This provisional tolerance was set before inspecting the output.
It is not a validated equivalence margin. Report forearm recall and arm
accuracy to detect tradeoffs. Compare against frozen predictions and the
simple control at the same label budget.

Each of six runs serves once as the target per outer seed. For each target,
score all five single runs, ten pairs and the sole five run set from the
remaining runs. Average correctness across choices within each event.
Do not pool predictions across choices. A labeled run supplies eight events,
two per class. Participants are isolated from group training. Only calibration
labels from the target participant enter the individual transformation.
All preprocessing of unlabeled test runs remains offline.

The all choices comparison allows future calibration data. Separately use
the first one or two runs and evaluate on runs 3 through 6. Compare all
three chronological budgets on run 6 only. The latter has only two upper
arm events per person, so uncertainty can be substantial.

Check every frozen and five run prediction against the prior archive, both
personalized methods, all 30 folds. Average over seeds and choices before
resampling 62 people with replacement 20,000 times (seed 20261212).
Intervals condition on fitted models and are exploratory.

## Replay

Package with `python3 scripts/build_calibration_efficiency.py` and push
the interpretation Kaggle folder `calibration_efficiency`. All fitting
and statistics execute on Kaggle. Require complete stage and 30 folds in
efficiency.json. Correct counts have denominators 5, 10 and 1 for budgets
1, 2 and 5. Prefix predictions use negative one for unavailable events.

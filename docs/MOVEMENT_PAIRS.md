# Does voxel scaling separate the two arm movements?

28 December 2026 UTC. Private Kaggle job kazmirfahrierniloy/thesis-movement-pairs v1 completed. Exploratory follow up to [class subspaces](CLASS_SUBSPACE.md). HCP lacks the forearm versus upper arm contrast and is not a replication for this endpoint.

## Results

Scaling helped both pairs. The full spectrum binary gain for arms minus legs was −0.20 percentage points (paired 95% participant bootstrap interval −2.03 to +1.57). Legs started slightly higher. There is no clear preferential gain and this is not a test of equivalence. Arm accuracy improved in all five seeds.

| Endpoint | Fixed (%) | Voxel (%) | Change in points (95% interval) |
| :--- | ---: | ---: | ---: |
| Forearm versus upper arm, binary | 73.83 | 79.14 | +5.31 (3.99 to 6.67) |
| Left versus right leg, binary | 75.28 | 80.79 | +5.51 (4.13 to 6.91) |
| Forearm recall, four classes | 77.23 | 82.39 | +5.16 (3.09 to 7.26) |
| Upper arm recall, four classes | 67.90 | 74.68 | +6.77 (4.97 to 8.66) |
| Left leg recall, four classes | 78.71 | 83.79 | +5.08 (3.23 to 7.02) |
| Right leg recall, four classes | 68.92 | 76.10 | +7.18 (4.97 to 9.46) |

In four class decoding, arm swaps fell from 25.39% to 20.38% of arm predictions. Arm events classified as legs also fell (152 to 81 of 7440). Scaling corrected 652 arm predictions but spoiled 208, for 444 net corrections across five repeats. The corresponding leg counts were 688 corrected and 232 lost. These are repeated predictions, not distinct events.

In the first 50 components, binary gains favored arms (+5.46 versus +2.96 points; difference +2.50, interval +0.16 to +4.77). Beyond rank 50, gains numerically favored legs (+3.21 arms versus +4.66 legs; difference −1.45, interval −3.44 to +0.56). These secondary comparisons are unadjusted for multiple bands. The full normalized arm contrast alignment rose from 0.00258 to 0.00532 and leg alignment from 0.00174 to 0.00282. Stronger alignment does not imply a proportionally larger accuracy gain.

The log recorded 30 fits and five completed seeds. All 90 reference scores (nine bands including full, two scaling conditions, five seeds) matched. Confusion totals, swap rates, net corrections and paired differences were checked against the [aggregate output](../findings_2026-08-18_interpretation/experiments/movement_pairs.results.json).

## Decision rule

Primary: change in full spectrum binary forearm versus upper arm accuracy. Compare that change directly with the change for left versus right leg on the same participants. Positive gain difference favors arms. Report both gains even if their difference is uncertain. Do not infer a difference from separate intervals. Check fixed performance before calling legs easier.

Secondary: four class recall by movement, reciprocal swaps within each pair, corrections and losses. A reduction in arm swaps alone could reflect more errors into leg classes. Inspect the confusion matrices together with the binary result. Rows are truth, columns prediction, ordered left leg, right leg, forearm, upper arm. Counts include five predictions per event, not five independent observations.

## Method

Use the corrected ds004044 events, 62 participants, 372 runs and 2976 events. Preserve five seeds and six subject folds per seed. Both arms of the comparison center complete unlabeled runs. Fixed uses original training voxel scales, voxel uses centered training scales. Fit PCA to all training movements only. For each pair fit separate binary SVMs using only those training examples, with C equal to inverse mean training kernel diagonal for that pair and band. No tuning or assignment constraints. Evaluate only on held out events belonging to the pair, a diagnostic with known movement family, not a deployable four class score.

Measure the dot product of training and held out class mean differences divided by full mean training energy. Check that disjoint band contributions sum to the full contrast. Scaling changes the axes. Alignment is descriptive and cannot isolate movement from visual cues or task design. Rank bands are secondary, not independent tests.

Average repeats within each participant before 20000 paired participant bootstrap draws for descriptive 95% intervals. These condition on fitted models and do not account for exploratory selection. Require reproduction of prior four class accuracy for every seed, band and scaling condition.

Stage with `python3 scripts/stage_movement_pairs.py /path/outside/repo/new_folder`, then use `kaggle kernels push -p /path/outside/repo/new_folder` with authorized private inputs. Only aggregate results belong in this repository.

# Does voxel scaling separate the two arm movements?

28 December 2026 UTC. Private Kaggle job kazmirfahrierniloy/thesis-movement-pairs v1 launched. Results pending. Exploratory follow up to [class subspaces](CLASS_SUBSPACE.md). HCP lacks the forearm versus upper arm contrast and is not a replication for this endpoint.

## Decision rule

Primary: change in full spectrum binary forearm versus upper arm accuracy. Compare that change directly with the change for left versus right leg on the same participants. Positive gain difference favors arms. Report both gains even if their difference is uncertain. Do not infer a difference from separate intervals. Check fixed performance before calling legs easier.

Secondary: four class recall by movement, reciprocal swaps within each pair, corrections and losses. A reduction in arm swaps alone could reflect more errors into leg classes. Inspect the confusion matrices together with the binary result. Rows are truth, columns prediction, ordered left leg, right leg, forearm, upper arm. Counts include five predictions per event, not five independent observations.

## Method

Use the corrected ds004044 events, 62 participants, 372 runs and 2976 events. Preserve five seeds and six subject folds per seed. Both arms of the comparison center complete unlabeled runs. Fixed uses original training voxel scales, voxel uses centered training scales. Fit PCA to all training movements only. For each pair fit separate binary SVMs using only those training examples, with C equal to inverse mean training kernel diagonal for that pair and band. No tuning or assignment constraints. Evaluate only on held out events belonging to the pair, a diagnostic with known movement family, not a deployable four class score.

Measure the dot product of training and held out class mean differences divided by full mean training energy. Check that disjoint band contributions sum to the full contrast. Scaling changes the axes. Alignment is descriptive and cannot isolate movement from visual cues or task design. Rank bands are secondary, not independent tests.

Average repeats within each participant before 20000 paired participant bootstrap draws for descriptive 95% intervals. These condition on fitted models and do not account for exploratory selection. Require reproduction of prior four class accuracy for every seed, band and scaling condition.

Stage with `python3 scripts/stage_movement_pairs.py /path/outside/repo/new_folder`, then use `kaggle kernels push -p /path/outside/repo/new_folder` with authorized private inputs. Only aggregate results belong in this repository.

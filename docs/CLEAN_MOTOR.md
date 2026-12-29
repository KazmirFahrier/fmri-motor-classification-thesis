# Background, boundaries and motion

29 December 2026 UTC. [Private Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-clean-motor) started. Results pending. Exploratory sensitivity analysis prompted by the [outside mask result](REGION_SCALE.md), not a new model selection exercise.

## Four experiments

1. **Mask before spatial processing.** Invert each participant's saved affine registration to sample the verified MNI152NLin6Asym brain mask on the native denoised grid. Require registration Dice at least 0.70. Retain centers over 2 mm inside. Smooth the masked signal and mask separately, resample both, divide by support and standardize only retained values. Zero all other positions. This is an approximate anatomical mask, not individual tissue segmentation. It cannot undo effects introduced before the public denoised scans were released.
2. **Boundary controls.** Separately process the interior beyond 6 mm, a band within 6 mm on either side of the surface, and exterior beyond 6 mm. Distances are between sampled voxel centers. No smoothing across compartments. Use a fixed 24 cubed grid and sigma 1.4 native voxels. Compare four class accuracy to nominal 25% chance, not a permutation test. A constant representation defaults to class zero. The boundary includes cortex, not just contamination.
3. **Motion only.** Estimate six rigid parameters from each raw scan relative to volume 112 with the [paired audit estimator](../scripts/measure_arm_pairs.py). Check a synthetic displacement per scan. Use the six centered parameters, first differences, squares of both and frame displacement over onset through sample 10 inclusive. No imaging features enter this classifier. Both motion and boundary controls use the same subject folds, training standardization and linear SVM with inverse mean training energy as C. Scores for arms are four class recall on arm events, not binary accuracy.
4. **Benchmark sensitivity.** Rebuild all four previously selected combinations of grid size and smoothing from the denoised scans. Compare the original two resampling steps, direct resampling without masking, direct resampling with masking and finally masking with additional motion regression. Regress the 24 centered terms from the entire run at retained voxels before smoothing, without labels. This can remove genuine task responses correlated with movement. Compare every stage against the reference and against its immediate predecessor.

## Locked evaluation

Use the [corrected event pairing](KNOWN_ISSUES.md) throughout. Retain 62 participants, six runs each, eight events per run, lags 3 through 10, run centering and linear detrending. Hold the archived training fold choices fixed across branches. No new search, no expectation of exact equality to published scores based on the original timings. Verify all 30 splits against the private recovery archive. Report overall, arm, leg, forearm and upper arm performance. Average five seeds within each person before paired participant bootstrap intervals (20000 draws). These are descriptive, conditional on the fitted models.

* Independent SVM: no calibration labels, complete run preprocessing.
* Balanced assignment: additionally assumes two events per class.
* D5: personal arm adaptation with the other five labeled runs, rotating the test run.
* Frozen specialist: D5 plus the mirrored repetition and count check at the least confident position. This is a personalized complete run rule, not independent prediction.

Primary sensitivity is the change from the corrected reference to the masked motion adjusted branch for independent SVM and the frozen specialist, reported separately. Inspect intermediate steps before attributing changes. Motion estimates are image derived proxies and do not measure actual limb execution. Differences do not isolate neural causality.

## Replay and checks

Build outside the repository with `python3 scripts/stage_clean_motor.py /private/new_folder /private/res-02_desc-brain_T1w.nii.gz` and submit with `kaggle kernels push -p /private/new_folder`. Requires the private regional registration and prediction recovery outputs. [Analysis](../scripts/clean_motor.py) and [builder](../scripts/stage_clean_motor.py). Staged script SHA256: `41c11c935746619331ce1f7b23bf1cc8f103cf741c19435ffce6cc9bd15e7cce`.

Check 372 scan verifications, 62 private checkpoints, 120 benchmark fold evaluations, mask ranges and maximum synthetic errors. Inspect the aggregate controls.json before reporting results. Keep participant archives, logs and source images off GitHub.

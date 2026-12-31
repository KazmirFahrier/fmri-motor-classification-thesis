# Background, boundaries and motion

31 December 2026 UTC. [Private Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-clean-motor) completed. Exploratory sensitivity analysis prompted by the [outside mask result](REGION_SCALE.md), not a new model selection exercise. [Aggregate results](../findings_2026-08-18_interpretation/experiments/clean_motor.results.json).

## Findings

All four models retained high accuracy after masking. None retained 90% after additional motion regression. Accuracy (%) on the corrected event pairing is shown below. Direct changes only resampling; masked adds spatial exclusion; adjusted also regresses motion. Intervals are paired participant bootstrap estimates or participant intervals for a single score.

| Decoder | Reference | Direct | Masked | Adjusted (95% interval) |
| :--- | ---: | ---: | ---: | ---: |
| Independent | 88.69 | 88.70 | 88.62 | 81.34 (79.42 to 83.19) |
| Balanced assignment | 92.05 | 92.13 | 92.18 | 86.08 (84.11 to 87.96) |
| D5 | 91.30 | 91.24 | 91.22 | 83.00 (81.22 to 84.70) |
| Specialist | 93.08 | 93.05 | 93.33 | 84.74 (82.85 to 86.57) |

Changes in percentage points calculated before rounding:

| Decoder | Masked minus direct | Adjusted minus masked | Adjusted minus reference |
| :--- | ---: | ---: | ---: |
| Independent | −0.07 (−1.09 to 0.96) | −7.28 (−9.43 to −5.12) | −7.35 (−9.52 to −5.18) |
| Balanced assignment | +0.05 (−1.16 to 1.26) | −6.10 (−8.12 to −4.11) | −5.97 (−8.08 to −3.84) |
| D5 | −0.02 (−0.91 to 0.89) | −8.23 (−10.03 to −6.47) | −8.31 (−10.11 to −6.50) |
| Specialist | +0.28 (−0.67 to 1.27) | −8.59 (−10.50 to −6.73) | −8.34 (−10.26 to −6.45) |

On arm events, four class accuracy fell from 83.98% masked to 75.05% adjusted for independent decoding and from 91.65% to 80.52% for the specialist. These are not binary arm scores. The specialist requires labeled calibration and a known schedule. Balanced assignment uses known class counts. Neither is a substitute for independent prediction.

## Diagnostic controls

| Input alone | Four class accuracy % (95% interval) |
| :--- | ---: |
| Interior beyond 6 mm | 87.89 (85.97 to 89.71) |
| Boundary within 6 mm | 79.63 (77.64 to 81.57) |
| Distant exterior beyond 6 mm | 49.13 (46.23 to 51.94) |
| Estimated motion | 62.15 (59.11 to 65.09) |

All exceeded nominal 25% chance. The interior probe did not receive additional motion regression. These separate probes measure predictive information, not the fraction of model decisions driven by each source. Exterior predictability may reflect approximate masks, interpolation or upstream processing. The motion estimates may capture task responses as well as head movement. The accuracy drop therefore cannot be assigned entirely to artifact removal. A useful next control is to compare true motion regression against temporally shifted nuisance regressors with matched rank.

## Verification

Checked 372 unique scan records, 62 checkpoints, all 30 folds in each of four branches, five seed means, class group consistency and every paired difference. The strict mask retained 29.17% to 37.28% of grid positions. Mean estimated frame displacement was 0.193 mm. Maximum absolute synthetic component errors were 0.137 mm and 0.00272 radians. Synthetic recovery does not validate all observed motion. Aggregate SHA256: `4d312c896eabbc5ed42a40660986a84014251cd7d5874f207e99e5743fd90e51`.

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

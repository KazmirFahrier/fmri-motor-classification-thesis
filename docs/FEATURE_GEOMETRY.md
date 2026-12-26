# Feature geometry and regularization

## Findings

The original SVM settings explain much of the difference in response to uniform scaling. They do not explain the entire voxel weighting effect. Run centering, global rescaling and relative voxel weighting are distinct operations.

**Variance before classifier standardization.** Percentages of squared variation around the grand map. Discovery uses the proposed timing correction. HCP uses block estimates rather than the discovery event averages. The participant term is not a measure of anatomy alone.

| Component | Discovery % | HCP % |
| :--- | ---: | ---: |
| Participant mean | 98.5860 | 13.4315 |
| Run within participant | 1.1577 | 11.7517 |
| Movement | 0.0023 | 0.5340 |
| Participant by movement | 0.0373 | 17.5077 |
| Run by movement within participant | 0.0728 | 17.0067 |
| Repetition residual | 0.1438 | 39.7684 |

Run centering removes the first two terms and retains 0.256% versus 74.817% before standardization. The fractions below differ because each feature is now weighted by the training scale.

**Training geometry.** Fixed means centering with the original training voxel scales. Voxel means recomputing scales after centering. Energy is mean squared norm per training event. The normalized penalty is C times energy. Top ten is the fraction of covariance in the first ten components. Effective rank is the participation ratio, and K90 is the number of components needed for 90% of variance. Rows average 30 discovery fits or two HCP directions, not independent samples.

| Cohort and input | Energy | Normalized penalty | Top ten | Effective rank | K90 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Discovery raw | 13824 | 1.3824 | 49.68% | 24.5 | 41.1 |
| Discovery fixed | 89.51 | 0.00895 | 16.54% | 177.0 | 812.9 |
| Discovery voxel | 13824 | 1.3824 | 12.59% | 272.9 | 903.8 |
| HCP raw | 9640 | 96.4 | 13.18% | 222.5 | 371.5 |
| HCP fixed | 7179.53 | 71.795 | 14.31% | 204.4 | 352.5 |
| HCP voxel | 9640 | 96.4 | 14.22% | 206.3 | 353.5 |

Fixed retained 0.648% versus 74.476% of standardized raw training energy. Discovery had 13,824 active columns; HCP had 9,640 of 35,557. Compare spectral changes within each cohort because training sizes, dimensions and constraints differ.

**Sensitivity.** Accuracy in percent at each common normalized penalty. The grid describes the previously examined splits and does not select a new model.

| Penalty | Discovery raw | Fixed | Voxel | HCP raw | Fixed | Voxel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 26.539 | 33.394 | 41.956 | 39.875 | 52.375 | 52.375 |
| 0.01 | 26.539 | 33.488 | 41.956 | 39.875 | 52.375 | 52.375 |
| 0.1 | 26.539 | 52.097 | 61.949 | 39.875 | 52.375 | 52.375 |
| 1 | 26.539 | 73.192 | 79.241 | 73.375 | 83.625 | 82.500 |
| 10 | 28.145 | 74.086 | 79.308 | 75.250 | 84.125 | 83.250 |
| 100 | 29.099 | 73.931 | 79.120 | 75.250 | 84.125 | 83.250 |
| 1000 | 28.810 | 73.931 | 79.120 | 75.250 | 84.125 | 83.250 |

Uniform scaling shifts the fixed representation along its curve without changing relative covariance. Discovery moved from about 0.009 to 1.38, crossing a steep rise. HCP moved from about 72 to 96, both within the observed plateau. HCP was sensitive at lower penalties. The earlier zero gain does not mean that regularization is irrelevant.

At matched energy, voxel weighting added 5.19 to 9.85 points in discovery across the grid and changed HCP accuracy by minus 1.125 to zero points. At penalty 1 the paired changes were +6.05 points (95% interval 4.99 to 7.11) and minus 1.125 points (minus 1.75 to minus 0.50). The larger redistribution of discovery variance is consistent with this difference but does not demonstrate which directions carry movement information. No causal attribution to spectra or participants follows from these two pipelines.

## Execution

Protocol commit `6539c24`. On 26 December Kaggle completed [discovery version 1](../findings_2026-08-18_interpretation/experiments/geometry_discovery.results.json) and [HCP version 12](../findings_2026-08-18_interpretation/experiments/geometry_hcp.results.json). HCP version 11 stopped before any scans. Version 12 used the same code with refreshed attachments. All five discovery seeds and both HCP directions reproduced the reference scores. Run `python3 scripts/check_feature_geometry.py` to check the aggregate reports.

## Starting evidence

The [discovery](../findings_2026-08-18_interpretation/experiments/scale_discovery.results.json) and [HCP](../findings_2026-08-18_interpretation/experiments/scale_hcp.results.json) controls already establish a difference in scale. On centered maps, the mean ratio of training energy with recomputed versus raw voxel scales was 154.60 across 30 discovery fits and 1.343 across two HCP directions. These are equivalent C multipliers, not accuracy gains or fractions of raw variance. The original C values were 0.0001 and 0.01 respectively. Neither the multiplier nor C alone identifies the operating regime.

## Protocol

Locked 26 December 2026 before submission. Exploratory follow up to [scaling controls](SCALE_CONTROL.md). Reuse corrected discovery windows and all 30 subject folds, and HCP v10 features with both schedule directions and the same 60 development and 40 test participants. Require prior raw, fixed, global and voxel accuracies in every repeat or direction before saving. No model selection or replacement of the original estimates.

1. Partition total squared variation around the grand map into participant, run within participant, movement, participant by movement, run within participant by movement and repetition residual. Check closure on the complete balanced arrays. HCP run terms include direction and order. This descriptive partition uses labels and does not supply classifier inputs.
2. On training data alone compare raw standardized, centered with raw scales (fixed), and centered with recomputed scales (voxel). Report mean squared norm per event, energy per feature, active columns, energy retained after centering and energy matching multiplier. Compare the original C times mean squared norm. Do not compare absolute intensities between acquisitions.
3. Compute covariance spectra through training Gram eigenvalues. Report normalized leading and top ten shares, components for 90% energy, participation ratio, entropy rank and participation ratio relative to the sample rank ceiling. Summarize normalized cumulative energy at fixed rank fractions. Global scaling preserves normalized spectra. Ranks depend on sample size and within run constraints.
4. Use the same linear SVM and existing scoring rules. Compare all three representations at C times mean squared training norm of 0.001, 0.01, 0.1, 1, 10, 100 and 1000. This removes uniform scale, not differences in class count or training size. Report all points, support fraction, paired voxel minus fixed and fixed minus raw changes with 20000 participant bootstrap intervals averaging repeats first. These are descriptive, conditional on fitted models, not simultaneous tests. Do not choose an optimum on test outcomes.

A steep curve near a low original penalty and a flat curve near a high one would support different operating regimes. Persistent separation at equal energy would suggest relative weighting matters. Covariance concentration does not establish label information, anatomy or causality. Task, preprocessing, grid, run count and acquisition differ. Publish aggregate data only.

Stage discovery with `python3 scripts/stage_geometry.py discovery /private/new_folder`. For HCP use `python3 scripts/stage_geometry.py hcp /private/new_folder /private/v7.ipynb` and run the notebook privately with existing secrets.

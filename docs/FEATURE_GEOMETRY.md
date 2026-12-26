# Feature geometry and regularization

## Execution

Protocol commit `6539c24`. On 26 December Kaggle reported discovery version 1 and HCP version 12 running. HCP version 11 stopped at credential retrieval before any scans. Version 12 was launched in the private editor with refreshed attachments. All executable cells matched the staged source by syntax tree comparison. The results required for this analysis are geometry_discovery.json and geometry_hcp.json, not earlier scaling outputs.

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

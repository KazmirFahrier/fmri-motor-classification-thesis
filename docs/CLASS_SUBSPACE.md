# Class information across covariance ranks

## Execution

Protocol commit `82ac250`. Kaggle reported discovery v1 and HCP v14 running on 26 December. HCP v13 stopped at the secret check before any data access. The private editor retry matched the staged executable cells by syntax tree comparison. Require subspace_discovery.json and subspace_hcp.json, not prior geometry outputs. Check the four disjoint bands sum to one for variance and training contrast shares, reconstruct the two rank partitions, and verify all earlier full space accuracies before interpreting the results.

## Protocol

Locked 26 December 2026 before submission. Exploratory follow up to [feature geometry](FEATURE_GEOMETRY.md), not new independent validation. Reuse discovery timing amendment, all 30 participant folds and HCP v12 extraction and both opposite schedule tests on the same 60 and 40 split. No tuning.

Compare run centered maps with fixed raw training scales versus scales estimated after centering. Fit PCA separately on each training representation. Project held out maps with training axes and means only. Split descending covariance ranks into 1 to 10, 11 to 50, 51 to 200 and 201 through the end. Also test the first 50, everything after 50, and the fewest leading components reaching 50% or 90% training variance. Never whiten. Check that all four disjoint kernels reconstruct the full training and cross kernels.

Primary descriptive contrast: voxel minus fixed accuracy in the first 50 and after 50. Report all bands and full space at C times mean training squared norm = 1, separately normalizing each band. This compares decodability, not additive fractions of accuracy. Require the earlier full space scores at penalty 1 per repeat or direction. Compare full minus first 50 and full minus after 50. Average seeds or directions within person before paired percentile bootstrap (20000 draws). Intervals conditional on fits, not simultaneous tests.

For each disjoint band report training energy share, fraction of total training class centroid contrast energy and fraction of total signed train to test contrast alignment. Center each class centroid matrix across classes before taking its squared norm or cross product. Report signed alignment divided by total training feature energy as well, since signed shares can be negative or unstable. Use test labels only for scoring after predictions. All summaries descriptive. Do not infer additional information was created: scaling changes relative weights and PCA axes. The discovery condition sets and HCP cue, order and direction confounds remain. No anatomical or causal inference.

Stage with `python3 scripts/stage_subspace.py discovery /private/new_folder` or `python3 scripts/stage_subspace.py hcp /private/new_folder /private/v7.ipynb`. Keep notebooks and participant records private.

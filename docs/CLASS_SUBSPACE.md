# Class information across covariance ranks

## Findings, 27 December 2026

Scaling made movement classes easier to distinguish in discovery, particularly in the first 50 principal components. The gain did not replicate in HCP. In both datasets the remaining components alone predicted the movement labels more accurately than the first 50 alone. The remaining space has many more dimensions, so this is not a comparison per component.

Accuracy (%) on unseen participants at the common normalized penalty of 1. Fixed uses raw training voxel scales. Voxel recomputes scales after run centering. Both use complete unlabeled runs. Discovery has four classes (25% chance), HCP five (20%). These probes do not replace the original models.

| Training covariance ranks | Discovery fixed | Discovery voxel | HCP fixed | HCP voxel |
| :--- | ---: | ---: | ---: | ---: |
| 1 to 10 | 33.676 | 40.618 | 26.250 | 27.125 |
| 11 to 50 | 46.324 | 56.855 | 60.250 | 57.250 |
| 51 to 200 | 58.582 | 60.175 | 78.000 | 78.250 |
| 201 onward | 59.409 | 60.208 | 55.875 | 55.750 |
| First 50 | 47.715 | 59.093 | 53.500 | 53.000 |
| After 50 | 70.847 | 72.970 | 82.625 | 82.500 |
| Leading 50% variance | 57.843 | 67.151 | 66.375 | 65.250 |
| Leading 90% variance | 70.840 | 77.272 | 83.375 | 83.375 |
| Full | 73.192 | 79.241 | 83.625 | 82.500 |

**Paired changes.** Voxel minus fixed in percentage points, with descriptive 95% participant bootstrap intervals. Differences use unrounded scores.

| Ranks | Discovery | HCP |
| :--- | ---: | ---: |
| First 50 | +11.38 (9.81 to 12.92) | −0.50 (−2.13 to 1.13) |
| After 50 | +2.12 (0.65 to 3.58) | −0.13 (−1.50 to 1.38) |
| Full | +6.05 (4.99 to 7.12) | −1.13 (−1.75 to −0.50) |

The largest discovery gain among the four disjoint bands was at ranks 11 to 50: +10.53 points, positive in all five seeds. The corresponding HCP change was −3.00 points, negative in both directions. Beyond rank 50 the two separate discovery bands each had intervals spanning zero, although their combined gain was positive.

**Why variance alone is misleading.** In discovery, the first 50 components carried less training variance after scaling (36.15% to 30.78%) but more of the signed agreement between training and held out class contrasts (67.64% to 78.54%). The normalized alignment itself rose from 0.00257 to 0.00422. In HCP the same alignment share barely changed (49.53% to 48.86%), with normalized alignment 0.00222 to 0.00213. These are means across fits. Signed alignment is not a percentage of decodable information.

With voxel scaling, adding the first 50 back to the remaining components improved discovery accuracy by 6.27 points (3.96 to 8.70). HCP changed by 0.00 points (−2.63 to 2.63), not proof of equivalence. Each probe refits the classifier and matches training energy. Scaling changes the PCA basis, so gains do not establish recovery of specific suppressed axes. Movement labels may also reflect condition sets or visual cues.

## Execution

Protocol commit `82ac250`. Discovery v1 completed 30 fits across five seeds. HCP v13 stopped before data access; v14 used identical code, prepared all 100 participants and evaluated both directions on the same 40 held out participants. The full space scores reproduced the earlier geometry results. Run `python3 scripts/check_class_subspace.py` to check the reference scores, partitions and paired differences.

[Discovery aggregate](../findings_2026-08-18_interpretation/experiments/subspace_discovery.results.json) SHA256: `3d91d477ac0c111f3ccafd59624ac58fd62d2099baff465bc6b00815c2b5f07a`.

[HCP aggregate](../findings_2026-08-18_interpretation/experiments/subspace_hcp.results.json) SHA256: `e2cc14d915119e280c69ac8722c8e8528be44e1455ce0eae0658d4cd2126f5c3`.

## Protocol

Locked 26 December 2026 before submission. Exploratory follow up to [feature geometry](FEATURE_GEOMETRY.md), not new independent validation. Reuse discovery timing amendment, all 30 participant folds and HCP v12 extraction and both opposite schedule tests on the same 60 and 40 split. No tuning.

Compare run centered maps with fixed raw training scales versus scales estimated after centering. Fit PCA separately on each training representation. Project held out maps with training axes and means only. Split descending covariance ranks into 1 to 10, 11 to 50, 51 to 200 and 201 through the end. Also test the first 50, everything after 50, and the fewest leading components reaching 50% or 90% training variance. Never whiten. Check that all four disjoint kernels reconstruct the full training and cross kernels.

Primary descriptive contrast: voxel minus fixed accuracy in the first 50 and after 50. Report all bands and full space at C times mean training squared norm = 1, separately normalizing each band. This compares decodability, not additive fractions of accuracy. Require the earlier full space scores at penalty 1 per repeat or direction. Compare full minus first 50 and full minus after 50. Average seeds or directions within person before paired percentile bootstrap (20000 draws). Intervals conditional on fits, not simultaneous tests.

For each disjoint band report training energy share, fraction of total training class centroid contrast energy and fraction of total signed train to test contrast alignment. Center each class centroid matrix across classes before taking its squared norm or cross product. Report signed alignment divided by total training feature energy as well, since signed shares can be negative or unstable. Use test labels only for scoring after predictions. All summaries descriptive. Do not infer additional information was created: scaling changes relative weights and PCA axes. The discovery condition sets and HCP cue, order and direction confounds remain. No anatomical or causal inference.

Stage with `python3 scripts/stage_subspace.py discovery /private/new_folder` or `python3 scripts/stage_subspace.py hcp /private/new_folder /private/v7.ipynb`. Keep notebooks and participant records private.

# Scaling versus regularization

## Reproduction

From a clean checkout, run `python3 scripts/stage_scale.py /private/new_folder` and push that folder to the private Kaggle archive account. Version 1 of `thesis-corrected-scale` uses protocol commit `f6b900d`. Require 12 scan checks and five completed seeds before accepting scale_discovery.json.

With the original private v7 source, run `python3 scripts/stage_hcp_scale.py /private/v7.ipynb /private/new_hcp_folder`. Import the resulting transfer.ipynb into the authorized private pilot with its existing secrets. The builder reads only the roster literal and reconstructs the notebook from repository code. Do not publish notebook copies or credentials. Require both reference checks in scale_hcp.json before interpreting the contrasts.

## Protocol

Amendment locked 25 December 2026 before execution. Exploratory analysis on previously examined cohorts. No new independent test. Never replace the frozen release scores.

For ds004044 use the archived unsmoothed sequence means. Apply the [proposed event correction](KNOWN_ISSUES.md) only to the two flagged participants via corrected_records. Rebuild from all 12 T1w denoised scans, verify the old windows against archived sequences first, then use corrected onsets and labels. No mapping selection by accuracy. Require 62 participants, 372 runs and 2976 events. Repeat the six term partition and the original five seeds and six folds. Keep linear SVC C at 0.0001.

For HCP S1200 reuse private v7 extraction, roster, five classes, same 60 and 40 split and both opposite schedules. Use source development folds to choose C separately for raw and centered reference as in v7. Freeze the centered choice for every centered control. Require original counts 304 and 298 raw, 332 and 334 centered, before interpreting. No claim of direct four class replication.

Compare raw reference, centered maps divided by raw training voxel SD (fixed), fixed multiplied by one global factor g matching the squared training norm of centered voxel standardization (global), and standard centered voxel scaling (voxel). Fit means, scales and g on training data only. Centering requires all unlabeled events of each run. Verify global kernel equals fixed kernel times g squared. For a linear SVM this is equivalent to multiplying C by g squared; check prediction agreement with that explicit fit. Report discrepancies rather than selecting a better result.

Primary paired contrasts in points: global minus fixed (uniform scale or effective regularization), voxel minus global (relative weighting at matched energy). Also report voxel minus raw and voxel minus fixed. Report 20000 paired participant bootstrap percentile intervals with fixed fits, averaging seeds or directions within person. Show each direction or seed separately. These are path specific comparisons, not physiological causes. Interpret HCP separately. No searches over thresholds or scale factors.

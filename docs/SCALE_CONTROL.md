# Scaling versus regularization

## Discovery results, 25 December 2026

Kaggle version 1 completed. All 12 original scan checks passed before replacing the windows for the two participants with the proposed alignment. All five seeds completed, covering 62 participants, 372 runs and 2976 events. The dataset maintainers have not confirmed the proposed mapping. This sensitivity analysis does not replace the original benchmark.

| Representation | Accuracy | 95% participant interval |
| :--- | ---: | ---: |
| Raw | 26.55% | 26.03 to 27.14 |
| Centered, raw scales | 33.42% | 31.65 to 35.33 |
| Centered, global scaling | 73.74% | 71.36 to 76.10 |
| Centered, equivalent C | 73.74% | 71.36 to 76.10 |
| Centered, voxel scaling | 80.13% | 77.97 to 82.16 |

Global scaling added 40.32 percentage points (paired 95% interval 37.68 to 43.00). Multiplying C by 145.83 to 170.68 across fits reproduced all 14,880 global predictions. At matched training energy, voxel scaling added 6.39 points (5.25 to 7.55), positive in all five seeds. Thus most of the scaling gain along this path was reproducible by changing the effective SVM penalty, but uniform scaling did not recover the full benefit. This does not compare separately optimized penalties or establish a neural cause. The 2.34 point difference from the archived 77.80% is descriptive, not an independent validation.

[Aggregate results](../findings_2026-08-18_interpretation/experiments/scale_discovery.results.json) SHA256: `ab79b7a89f96c6688dab58c0c87f792df844ed50d72ff8079dab48309b9c6ad9`. Intervals condition on the fitted models. HCP scaling results are pending.

## HCP status, 26 December 2026

The live version 10 log reached `features_ready 5`, confirming data access and successful feature extraction for the first five participants. This is not a classification result.

Version 10 was submitted through the private editor after refreshing both required secret attachments. Kaggle reported a running worker. The retrieved notebook is private with network access enabled and all five executable cells match version 9 by Python syntax tree comparison. No protocol change. Require all 100 feature sets, the four reference counts and the new aggregate file before interpreting the two contrasts.

Version 8 stopped at the first input. Version 9 repeated the same analysis with a diagnostic and reported `attach_hcp_secrets` before any S3 request. Check the notebook secret attachments before retrying. Neither run produced scale_hcp.json. Version 7 outputs establish the centering contrast only, not the separate scaling effects. This is an input failure, not a negative replication.

## Reproduction

HCP version 8 was submitted privately on 25 December 2026 using the builder from commit `8c787e6`. The ordered roster matched version 7, as did both analysis source hashes. The first two notebook cells were unchanged. The builder embeds the pinned sources instead of downloading them at runtime. Only aggregate results are intended for publication. A running status does not establish successful data access or reference reconstruction.

From a clean checkout, run `python3 scripts/stage_scale.py /private/new_folder` and push that folder to the private Kaggle archive account. Version 1 of `thesis-corrected-scale` uses protocol commit `f6b900d`. Require 12 scan checks and five completed seeds before accepting scale_discovery.json.

With the original private v7 source, run `python3 scripts/stage_hcp_scale.py /private/v7.ipynb /private/new_hcp_folder`. Import the resulting transfer.ipynb into the authorized private pilot with its existing secrets. The builder reads only the roster literal and reconstructs the notebook from repository code. Do not publish notebook copies or credentials. Require both reference checks in scale_hcp.json before interpreting the contrasts.

## Protocol

Amendment locked 25 December 2026 before execution. Exploratory analysis on previously examined cohorts. No new independent test. Never replace the frozen release scores.

For ds004044 use the archived unsmoothed sequence means. Apply the [proposed event correction](KNOWN_ISSUES.md) only to the two flagged participants via corrected_records. Rebuild from all 12 T1w denoised scans, verify the old windows against archived sequences first, then use corrected onsets and labels. No mapping selection by accuracy. Require 62 participants, 372 runs and 2976 events. Repeat the six term partition and the original five seeds and six folds. Keep linear SVC C at 0.0001.

For HCP S1200 reuse private v7 extraction, roster, five classes, same 60 and 40 split and both opposite schedules. Use source development folds to choose C separately for raw and centered reference as in v7. Freeze the centered choice for every centered control. Require original counts 304 and 298 raw, 332 and 334 centered, before interpreting. No claim of direct four class replication.

Compare raw reference, centered maps divided by raw training voxel SD (fixed), fixed multiplied by one global factor g matching the squared training norm of centered voxel standardization (global), and standard centered voxel scaling (voxel). Fit means, scales and g on training data only. Centering requires all unlabeled events of each run. Verify global kernel equals fixed kernel times g squared. For a linear SVM this is equivalent to multiplying C by g squared; check prediction agreement with that explicit fit. Report discrepancies rather than selecting a better result.

Primary paired contrasts in points: global minus fixed (uniform scale or effective regularization), voxel minus global (relative weighting at matched energy). Also report voxel minus raw and voxel minus fixed. Report 20000 paired participant bootstrap percentile intervals with fixed fits, averaging seeds or directions within person. Show each direction or seed separately. These are path specific comparisons, not physiological causes. Interpret HCP separately. No searches over thresholds or scale factors.

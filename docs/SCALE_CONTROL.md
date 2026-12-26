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

[Aggregate results](../findings_2026-08-18_interpretation/experiments/scale_discovery.results.json) SHA256: `ab79b7a89f96c6688dab58c0c87f792df844ed50d72ff8079dab48309b9c6ad9`. Intervals condition on the fitted models.

## HCP results, 26 December 2026

Kaggle version 10 reached `features_ready 100` and `HCP controls verified`. The [version 7 reference](S1200_RESULTS.md) counts reproduced exactly: raw 304 and 298, centered 332 and 334. Each direction has 400 blocks from the same 40 held out participants. The 60 development participants selected C = 0.01 for both references in both directions.

| Representation | LR to RL | RL to LR | Mean accuracy | Correct out of 800 |
| :--- | ---: | ---: | ---: | ---: |
| Raw | 76.00% | 74.50% | 75.25% | 602 |
| Centered, raw scales | 84.25% | 84.00% | 84.125% | 673 |
| Centered, global scaling | 84.25% | 84.00% | 84.125% | 673 |
| Centered, equivalent C | 84.25% | 84.00% | 84.125% | 673 |
| Centered, voxel scaling | 83.00% | 83.50% | 83.25% | 666 |

The original centered pipeline gained 8.00 percentage points over raw (paired 95% participant interval 5.50 to 10.375). Keeping the raw training scales while centering gained 8.875 points over raw. Thus the benefit did not require rescaling in this setting.

Global scaling added 0.00 points in each direction (paired interval 0 to 0). Multiplying C by 1.3466 and 1.3388 respectively reproduced all 800 global predictions. This verifies the algebra, not a benefit from the adjustment. Equal accuracy does not establish identical predictions between fixed and global scaling or equivalence for other C values.

Voxel scaling versus global scaling lost 1.25 and 0.50 points respectively, averaging a loss of 0.875 points (paired 95% participant interval for the loss 0.125 to 1.625). Neither positive scaling contrast from discovery replicated. The much smaller C multipliers, different maps, task and training protocol prevent attributing the difference to cohort alone. This exploratory reuse of the same HCP split is not a new validation of a selected winner. Intervals condition on the fitted models and schedules.

[Aggregate HCP results](../findings_2026-08-18_interpretation/experiments/scale_hcp.results.json) SHA256: `cb445c4f0b192f978e21f35199dc2cbcaf1b37ae567da30d2441ab84179c9ad0`.

## Execution history

Version 10 was submitted through the private editor after refreshing both required secret attachments. Kaggle reported a running worker. The retrieved notebook is private with network access enabled and all five executable cells match version 9 by Python syntax tree comparison. No protocol change. Require all 100 feature sets, the four reference counts and the new aggregate file before interpreting the two contrasts.

Versions 8 and 9 stopped before classification. Version 9 reported `attach_hcp_secrets` before any S3 request. Neither run produced scale_hcp.json.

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

# Known issues

Last updated: 2026-12-23. Reported results have not been changed because of anything on this page.

## Open

### 1. Two participants have event files that are one run out of step

For `sub-42` and `sub-52`, scans 1 to 6 belong with event files 6, 1, 2, 3, 4, 5. Two independent checks agree:

- **Event files alone.** Most participants take their six block orders from one shared list, one after another. A few skip an entry, and `sub-11` to `sub-14` and the last three files of `sub-24` use orders that nobody else has. For these two, file 6 holds the order that comes just before file 1: in each case the same two orders follow each other in nine other participants. No other participant shows this.
- **Scans.** Across all 720 ways to pair six scans with six event files, the pairing above agrees best between scans for both people. The released pairing ranks 546th and 601st.

Reproduce with `python scripts/check_event_file_order.py`, and add `--scans sub-42` for the second check (about 2.2 GB of downloads). The fault is in the public dataset, version 2.0.3, or in how it was exported. The dataset maintainers have not confirmed it.

What it affects:

- Every ds004044 result includes two participants scored against wrong labels. HCP S1200 and Midnight Scan Club results are not affected.
- These two people are the QC60 exclusions. Documents that call them weak, unstable or hardest describe the label fault, not their brains.
- Personalized models were calibrated on five wrongly labeled runs for these two people.

Expected size, from a separate rebuild on the public scans with the same folds and seeds. These are not archived results:

| Linear SVM on 24³ maps | Released event files | Corrected pairing |
| --- | ---: | ---: |
| Run centering | 77.79% | 80.14% |
| Run centering and detrending | 81.00% | 83.14% |
| The same with smoothing fixed at sigma 1.4 | 86.51% | 88.56% |
| The same with two predictions per class | 89.71% | 91.98% |

With smoothing, `sub-42` rises from 32.5% to 83.3% and `sub-52` from 21.7% to 95.8%. The other 60 participants barely change.

To fix it, use `corrected_records` in `scripts/check_event_file_order.py`, extract the event windows of these two people again, and repeat the benchmark and the personalized models. Block positions differ between runs, so swapping labels on features that are already extracted is not enough. The frozen protocol would need a dated amendment.

### 2. The manuscript still uses two withdrawn neural results

[Neural Lane Gate](../findings_2026-08-12/docs/NEURAL_LANE_GATE.md#required-reporting-change) withdraws the `0.2500` and `0.2629` results (`0.2648` balanced accuracy) because the training path was broken. Manuscript section 3.4 and the [main table](../manuscript/tables/main_benchmark.md) still list them as negative controls. The pooled run also kept the leaky split and still scored at chance, so these runs do not show what the original split was worth. The repaired network reached `0.7913` over the 30 folds.

### 3. Condition sets are confounded with both fine contrasts

Each run alternates two fixed sets of six movements. Left leg and forearm are in one set. Right leg and upper arm are in the other. A classifier can therefore separate left from right leg, or forearm from upper arm, partly by set. The design preserving permutation test keeps set membership fixed, so it does not rule this out for the fine contrasts.

This probably explains most of the transfer between leg and arm contrasts. The sets predict the direction of 27 of the 30 transfers in [Somatotopic Transfer](../findings_2026-08-17_twelve_class/docs/SOMATOTOPIC_TRANSFER.md). Reproduce with `python scripts/check_condition_set_transfer.py`. A shared motor code is not supported until this is ruled out.

### 4. Three older permutation tests use shuffles that the design does not allow

[Permutation Null](../findings_2026-08-12/docs/PERMUTATION_NULL.md), [Twelve Class Decoding](../findings_2026-08-17_twelve_class/docs/TWELVE_CLASS_DECODING.md) and [Cross Contrast Transfer](../findings_2026-08-18_interpretation/docs/CROSS_CONTRAST_TRANSFER.md) shuffle labels freely within a run. That breaks the condition sets and the mirrored second half. Their p values are descriptive. Each document now says so, and manuscript section 3.8 already treated the last two with caution. Only the four class SVM pipeline has a [design preserving test](CONFIRMATION_AUDIT_2026-09-25.md).

### 5. Voxel size in the native smoothing scripts

A comment in the archived Kaggle scripts gives the voxels as about 2.4 mm and the smoothing as 0, 4, 6 and 8 mm FWHM. The voxels are 2.0 mm, so sigma 0.7, 1.1 and 1.4 are 3.3, 5.2 and 6.6 mm. Results do not depend on the comment. The scripts are left as they were run.

## Fixed on 2026-12-23

- **A fresh clone failed 11 of 45 tests**, and so did the Quality workflow, because two evidence files were kept local. Both are now included and match the SHA256 values already published in the [manifest](../manuscript/artifact_manifest.json). `joint_preprocessing_nested.raw.json` was recovered from the copy inside the committed prediction recovery script. `motor_schedule_audit.raw.json` was regenerated with `scripts/audit_motor_schedule.py`.
- **Random flips were on in four training configs.** They mirrored left and right without swapping the leg labels. They are now off. Earlier network runs that used these configs had them on. The SVM results never used flips.

# Current Status

Last updated: 2027-01-02 UTC.

[Recovery tests](RECOVERY_TESTS.md): all four completed. Protected imaging added 3.68 accuracy points to conventional imaging plus motion (91.49% combined, not imaging alone). Regional gains were not specific to motor cortex. At 8 to 12 seconds protection helped discovery but hurt HCP. Task overlap did not establish why.

[Protected imaging and temporal transfer](TEMPORAL_EVIDENCE.md): all four comparisons complete. Imaging improved prediction over both motion controls by 25.33 percentage points. The delayed imaging advantage replicated in HCP, but the benefit of protecting task timing did not. Motion also carried timing information, so recovery cannot be attributed solely to neural activity.

[Incremental imaging and timing](INCREMENTAL_MOTION.md): all four tests completed. Imaging added predictive value beyond measured motion. Protecting task timing raised independent decoding from 81.34% to 87.44% and the personalized specialist from 84.74% to 91.90%. Delayed imaging was more predictive than early imaging even with ordinary regression. Protected motion traces alone scored 53.57% against 25% chance, so recovery without artifacts is not established.

[Motion sensitivity and accuracy recovery](MOTION_TESTS.md): both Kaggle jobs completed. Motion alone still distinguished 77.88% of matched arm events. The adjusted motor plus sensory probe reached 73.37% across four classes. Shifted regression also reduced accuracy, and projection did not recover it. These controls do not separate neural responses from motion artifacts.

[Background, boundary and motion controls](CLEAN_MOTOR.md): version 1 completed. Masking changed overall accuracy by less than 0.3 points per model. Additional motion regression reduced scores by 6.10 to 8.59 points, leaving independent decoding at 81.34%, balanced assignment at 86.08%, D5 at 83.00% and the personalized specialist at 84.74%. Motion estimates alone reached 62.15%. These are sensitivity results, not a separation of neural and artifactual signals.

[Regional scaling analysis](REGION_SCALE.md): version 2 completed. Excluding features outside the template mask reduced the arm scaling gain from 5.31 to 0.59 points. Four class accuracy inside was 81.55% fixed versus 81.26% rescaled. The result concerns voxel weighting after run centering, not the effect of centering itself. Background and boundary effects remain unresolved.

[Movement pair analysis](MOVEMENT_PAIRS.md): Kaggle version 1 completed. Scaling improved direct arm discrimination by 5.31 percentage points and leg discrimination by 5.51. The paired difference was inconclusive. All 90 reference scores reproduced.

[Class subspace analysis](CLASS_SUBSPACE.md): both Kaggle jobs completed. Scaling improved discovery accuracy by 11.38 points in the first 50 components and 2.12 beyond them. HCP showed no corresponding gain. Ranks above 50 alone retained substantial prediction in both cohorts. These are exploratory rank probes, not replacement benchmarks.

[Feature geometry](FEATURE_GEOMETRY.md): both jobs completed. Centering with raw training scales retained 0.65% of standardized training energy in discovery versus 74.48% in HCP. Uniform scaling moved discovery through a steep accuracy transition but left HCP on a plateau. At matched energy, voxel weighting improved discovery across the grid but never improved HCP. These are exploratory comparisons of different pipelines, not evidence of a biological cause.

[Scaling controls](SCALE_CONTROL.md): HCP version 10 reproduced 75.25% raw and 83.25% with the original centered pipeline. Centering with raw training scales reached 84.125%. Global scaling added no accuracy and estimating voxel scales after centering reduced accuracy by 0.875 points versus global scaling. The discovery scaling gains did not replicate. This exploratory comparison on the same HCP split does not replace the original benchmark.

> **Note, 2026-12-23.** The event files of `sub-42` and `sub-52` appear to be one run out of step with their scans, so both were scored against wrong labels. What this document says about them describes that fault, not their data. See [Known issues](KNOWN_ISSUES.md).

The [run variance analysis](RUN_VARIANCE.md) completed on Kaggle using the original ds004044 windows, including the two suspect participants. With centered inputs, refitting with raw voxel scales reached 32.80% versus 77.80% with scales estimated after centering. This exploratory result is not a corrected benchmark or a decomposition of HCP transfer.

The [manuscript](../manuscript/Q1_MANUSCRIPT.md) now leads with offline run normalization. It separates exploratory context effects from the conditional S1200 transfer result. Author declarations remain outstanding.

[S1200 motor pilot](S1200_MOTOR.md): Kaggle version 4 passed for one
participant. All 16 files, both runs and 20 blocks passed validation.
Version 5 matched all 100 unrelated participants to 1,600 S1200 objects.
The [design audit](S1200_DESIGN.md) found one shared order per direction.
Confirmation is blocked by the schedule design. Imaging QC is separate.
The [schedule transfer study](S1200_TRANSFER.md) is a separate conditional
test across directions and participants, not the original confirmation.

Private Kaggle version 6 finished with 100 of 100 participants eligible
and 1,600 objects checked. Both runs passed for everyone (200 runs, 2,000
movement blocks). This establishes technical eligibility, not decoding
performance or freedom from motion effects.

[Version 7 results](S1200_RESULTS.md): all 100 feature sets completed.
In 40 unseen participants, run centering increased five class accuracy
from 75.25% to 83.25%, gaining 7 and 9 points in the two directions.
The paired simultaneous interval was 5.125 to 10.75 points. Four class
accuracy rose from 77.19% to 84.84%. The smoothing selector chose no
smoothing in all four fits. These results are conditional on two schedules.

To rebuild version 7, run `python3 scripts/build_s1200_transfer.py PRIVATE_DIRECTORY`
with the official roster on stdin outside Git. This embeds the same checked
sources rather than downloading them during execution. Use a private Kaggle
notebook with the pilot secrets. Do not publish generated files.
This separate AWS study does not change the 2025 protocol.

[HCP amendment](HCP_AMENDMENT.md): the synthetic Kaggle checks passed.
BALSA access and the official 100 unrelated group were verified. A single
participant pilot transfer began. No 2025 release observations have been scored.
At 22:16 UTC Aspera reported 2.1 of 9.1 GB transferred. The partial file
size is not a progress indicator. The [pilot software test](HCP_ACCESS_CHECKLIST.md#synthetic-archive-test)
passed on Kaggle without human data. Real submission awaits archive verification.
BALSA subsequently reported a server shutdown dated December 16. See the
[acquisition decision](HCP_ACCESS_CHECKLIST.md#acquisition-decision-16-december-2026).
No full cohort transfer to the laptop or substitution of S1200.

[Matched event context](EVENT_CONTEXT.md): completed prefix 26.06%, full run
centering 77.80%, detrending 81.00%, known counts 84.88%. Different training
representations prevent attributing the entire difference to future data.

[External component tests](MSC_REPLICATION.md) completed on Kaggle. Across 400 blocks from ten participants, spatial cells reached 60.75%, maps 62.50% and count correction 62.75%. Neither gain was conclusive. The different labels preclude direct arm replication.

[Publication audit](JOINT_VALIDATION.md) reproduced every joint and veto
decision using a second implementation of the decision rules. Both focal
gains persisted in participant sensitivity checks. The joint advantage
over the specialist was inconclusive on run six alone. No compatible
independent cohort was verified. Report internal evidence only.

[Joint specialist](JOINT_SPECIALIST.md) reached 91.12% overall and
90.28% on arms. The separate regional veto on original D5 reached
90.45% with 228 fixes and zero correct D5 decisions lost on this cohort.
Both require five labeled calibration runs and the complete mirrored
design. Retain the 90.70% reference and confirm these candidates on new data.

[Regional detail](REGIONAL_DETAIL.md) improved D5 arm accuracy from
87.70% to 88.37% and overall accuracy from 88.92% to 89.25% with
personal weighting. The 102 fixes cost 52 correct decisions. Keep the
90.70% complete run specialist separate. The auxiliary session comparison
did not establish an external benefit.

[Preprocessing controls](PREPROCESS_PAIRS.md) separated repetitions
without eliminating clustering. [Arm geometry](ARM_GEOMETRY.md) showed
weak movement separation across several regions on double errors. The
personal contrast gained 0.14 points but lost 109 correct predictions.
Keep original D5 and the frozen complete run specialist unchanged.

[Correlated error analysis](CORRELATED_ERRORS.md) found weaker separation
of personal movement patterns when both arm repetitions failed. Errors
also clustered within runs after matching person and movement. Actual
limb execution remains unmeasured. No change to the frozen models.

[Repetition reliability](RELIABILITY.md) confirmed correlated errors.
The combined veto protected two of three losses but blocked 43 fixes.
Imaging alone protected one and blocked two. Neither improved overall
accuracy. Retain the frozen mirror and count candidate for confirmation.

[Frozen specialist audit](SPECIALIST_AUDIT.md) reproduced 90.70%. The
three losses involved three people, each with a wrong matching repetition
and two additional errors in the run. Keep the rule unchanged. This is
an internal check, not external confirmation.

[D5 specialist](SPECIALIST.md) reached 90.75% at full coverage with 44
correct decisions lost. The secondary mirror and count rule reached
90.70% with 268 fixes and three losses. Neither met strict preservation.
These are exploratory personalized results requiring complete mirrored
runs, not replacements for independent prediction.

[D5 selective prediction](CONFIDENCE.md) reached 91.33% at 87.50% coverage,
not at full coverage (88.92%). Upper arm accuracy remained below 90%.
Keep full D5 as the personalized reference. Deferral does not repair errors.

[Residual transfer](RESIDUAL_TRANSFER.md) reached 88.84% versus 88.92%
for D5. No tested residual preserved every correct decision. Keep D5.

[External temporal pretraining](EXTERNAL_TRANSFER.md) on two auxiliary
motor cohorts reduced arm discrimination on the thesis cohort. Keep the
original mean and D5. This was not independent external validation.

[Approximate surface screening](SURFACE_SCREEN.md) reached 86.40% overall
and 80.01% on arms. No clear improvement over matched volume controls.
Full resolution nonlinear surface projection remains untested.

[Single trial GLM estimation](TRIAL_GLM.md) showed no reliable gain
over matched windows. The blend reached 86.29% versus 86.31% frozen.

[Arm representation learning](REPRESENTATIONS.md) completed all 30 folds.
The five run blend reached 88.80% overall versus 88.92% for D5. Neither
blend established improvement. Keep the previous benchmarks unchanged.

[Task variability and accuracy limits](TASK_VARIABILITY.md) found
repeatable arm distinctions but no clear run 1 peak shift. A threshold
chosen using test labels reached 89.15% overall versus 86.26% when
calibrated on other runs. No universal dataset ceiling was identified.

[Motor network diagnostics](MOTOR_NETWORKS.md) found stronger motor and
sensory correlation for upper arm events but no reliable improvement in
binary classification over activation alone. Frozen results are unchanged.

[Fine scale analysis](FINE_MOTOR.md) found more repeatable arm contrasts
after smoothing in 62 selected scans, without a reliable matching gain
on the 26 errors. Retain frozen preprocessing.

[Regional patterns](MOTOR_REGIONS.md) showed no clear shift across six
motor regions in the 26 matched errors. Finer spatial changes remain possible.

[Within participant variability](EXECUTION_VARIABILITY.md) examined 26
unresolved errors with correct repetitions. Neither excess head motion nor
movement substitution was established. Retain all events.

[Arm response reconstruction](ARM_RESPONSE.md) and
[selective personalization](SELECTIVE.md) completed on Kaggle.
Neither switch rule reliably recovered persistent errors while preserving
correct decisions. Keep the frozen decoder. The first run excess remains unexplained.

## Current Confirmation Audit

Frozen prediction recovery version 1 completed and reproduced all 30 folds.
The [arm error audit](ARM_ERROR_AUDIT.md) found poorer discrimination in run 1
and a repeatable participant specific direction of confusion.
The [first run audit](FIRST_RUN_AUDIT.md) traces the excess to persistent
arm swaps. The [matched image audit](MATCHED_ARM_PAIRS.md) found greater
within event pattern stability in errors across 67 pairs, with no clear
increase in estimated head motion. The [regional audit](ARM_SPECIFICITY.md)
found weaker movement evidence despite that stability, with no established
visual explanation. The [movement specific comparison](MOVEMENT_SPECIFIC.md)
completed all 30 folds. Arm accuracy reached 82.96% versus 82.49% with
uncertain improvement and slightly lower upper arm recall.
[Personal functional alignment](FUNCTIONAL_ALIGNMENT.md) with five labeled
runs improved upper arm recall from 79.46% to 84.81%. This is a separate
personalization result. [Calibration efficiency](CALIBRATION_EFFICIENCY.md)
found 83.75% upper arm recall with two labeled runs averaged across choices.
The chronological run 6 gap exceeded the planning tolerance.
[Unlabeled alignment](UNLABELED_ALIGNMENT.md) reached 82.82% upper arm
recall using five runs with pseudo labels. Neither unlabeled approach
met the tolerance versus labeled alignment.
[Semi supervised alignment](SEMISUPERVISED_ALIGNMENT.md) met the planning
tolerance with two labeled runs plus two or three unlabeled runs, with
little average gain over two labeled alone. See
[spatial correspondence](SPATIAL_CORRESPONDENCE.md) for the 139 persistent
errors. Overall anatomical mismatch was weakly associated with errors.
Score separation and directional preference tracked errors on separate runs.
[Personal boundaries](PERSONAL_BOUNDARY.md) improved pooled arm accuracy
to 87.70% with five labeled runs but did not establish a two run upper
arm gain over alignment alone. [Adaptive personalization](ADAPTIVE_PERSONAL.md)
did not improve on fixed D at one, two or five labeled runs.
[Personal timing](PERSONAL_TIMING.md) gained 0.26 percentage points of
arm accuracy with two runs but only 0.04 in the chronological comparison. See
[the recovery protocol](PREDICTION_RECOVERY_2026-09-26.md) and
[external execution gates](EXTERNAL_EXECUTION_GATES_2026-09-26.md).

The completed joint preprocessing comparison has been recovered and its summaries
validated: independent fold mean balanced accuracy `0.8627083333`, complete run
assignment `0.8929482323`. Historical smoke observed folds reconstruct exactly.
All 372 public event schedules confirm mirrored repetitions. The old unrestricted
shuffle fails to preserve this design and is diagnostic only. The amended conditional
null completed all 200 draws over six folds. Observed balanced accuracy was
`0.8642045455`, null mean `0.4075582386`, and null maximum `0.4351325758`.
No draw reached the observed score; the plus one p value is `1/201 = 0.0049751244`.
All observed fold scores and selections reconstruct exactly, and progress agrees
with the final artifact. Retrieved Kaggle source matches the frozen code hash.
This is conditional evidence beyond the preserved schedule, not a nominal 25 percent
chance test or a replacement for the 30 fold headline estimate. Records are tracked in
`findings_2026-08-18_interpretation/experiments/q1_confirmation.results.json`.
HCP evaluation remains pending. The manuscript remains a working draft.
See [the dated audit](CONFIRMATION_AUDIT_2026-09-25.md) for evidence and limitations.

## Historical July Closeout

This repository records the completed full-dataset investigation and frozen confirmation state for 4-class motor-task fMRI classification. The unpublished manuscript and private paper PDFs are intentionally not part of this public repo.

Broad discovery is closed. See [Investigation Closeout](INVESTIGATION_CLOSEOUT.md) for the frozen claims and reproduction commands, and [External Confirmation](EXTERNAL_CONFIRMATION.md) for the compatibility search.

## Kaggle Run Archive

The entries below are completed historical lanes, not a live account inventory;
the legacy neural lane must not be resumed.

| Experiment | Kaggle kernel | Status | Purpose |
| --- | --- | --- | --- |
| Full-dataset pooled legacy baseline | [`b6uejhvvnmiwb/thesis-legacy-full-resume`](https://www.kaggle.com/code/b6uejhvvnmiwb/thesis-legacy-full-resume) | Stopped by controlled policy at epoch 25 | Quantify the full-data pooled-split baseline for the Phase 1 leakage-gap comparison. |
| Full-dataset subject-wise evaluation | [`kazmirfahrier/thesis-7batch-gpucompat-runner`](https://www.kaggle.com/code/kazmirfahrier/thesis-7batch-gpucompat-runner) | Complete; final artifacts refreshed | Continue leakage-aware subject-wise 5-fold evaluation plus holdout. |
| Corrected clip feature-transfer diagnostic | [`b6uejhvvnmiwb/thesis-corrected-clip-baseline`](https://www.kaggle.com/code/b6uejhvvnmiwb/thesis-corrected-clip-baseline) | Version 16 complete | Full-cohort `32³`, `clip_window_stride=1` diagnostic tested whether the spatial-resolution improvement continues beyond `24³`. |
| Continuous temporal-basis extraction | [`b6uejhvvnmiwb/thesis-temporal-basis-full-cohort`](https://www.kaggle.com/code/b6uejhvvnmiwb/thesis-temporal-basis-full-cohort) | Version 1 complete; outputs downloaded | Extracted per-event within-response basis maps from continuous BOLD and tested whether simple temporal coefficients improve the arm branch. |

## Known Progress

- Dataset manifest built successfully for all seven public batches.
- Working set size: 23,808 samples, 62 subjects, 372 runs, 4 balanced motor classes.
- Full-dataset pooled legacy run has a resumable artifact tree at `kazmirfahrier/thesis-legacy-full-artifacts`.
- The pooled legacy run resumed on a Tesla P100 from epoch 8 and saved through epoch 9 before Kaggle stopped the notebook for max allowed execution duration.
- The Niloy pooled legacy resume ran on a Kaggle Tesla P100, resumed from epoch 10, and saved through epoch 11 before Kaggle stopped it for max allowed execution duration.
- Latest pooled epoch-11 validation snapshot: accuracy 0.2386, balanced accuracy 0.2412, macro F1 0.1970, MCC -0.0140, ROC-AUC 0.4861, PR-AUC 0.2496. This is not a final result.
- Training accuracy improved to 0.3666 by epoch 11, but validation remains near chance, so the run is not yet showing useful full-dataset pooled generalization.
- The pooled artifact dataset `kazmirfahrier/thesis-legacy-full-artifacts` has been refreshed from the epoch-11 checkpoint and is ready for resume from epoch 12.
- The Lover resume ran on a Kaggle Tesla P100 but reproduced epochs 10-11 instead of advancing, likely because Kaggle mounted a stale artifact copy shortly after the dataset refresh.
- The pooled legacy resume was relaunched as `b6uejhvvnmiwb/thesis-legacy-full-resume` version 1 with a resume guard that should fail fast unless the mounted checkpoint can resume at epoch 12.
- The B6 guarded resume passed the epoch-12 guard, used a Kaggle Tesla P100, saved epochs 12 and 13, then stopped at Kaggle's max allowed execution duration.
- Latest pooled epoch-13 validation snapshot: accuracy 0.2419, balanced accuracy 0.2437, macro F1 0.2285, MCC -0.0090, ROC-AUC 0.4931, PR-AUC 0.2513. This is not a final result.
- Training accuracy reached 0.3973 by epoch 13, while validation remains near chance.
- The pooled artifact dataset `kazmirfahrier/thesis-legacy-full-artifacts` has been refreshed from the epoch-13 checkpoint and is ready for resume from epoch 14.
- The first main-account epoch-14 attempt failed fast because Kaggle still mounted the older epoch-11 artifact; the guard prevented wasted GPU time.
- After Kaggle's dataset listing updated to the May 16 artifact files, `kazmirfahrier/thesis-legacy-full-resume` was repushed as version 2 with the same epoch-14 guard.
- The main-account guarded resume passed the epoch-14 guard, used a Kaggle Tesla P100, saved epochs 14 and 15, then stopped at Kaggle's max allowed execution duration.
- Latest pooled epoch-15 validation snapshot: accuracy 0.2365, balanced accuracy 0.2381, macro F1 0.2227, MCC -0.0167, ROC-AUC 0.4960, PR-AUC 0.2521. This is not a final result.
- Training accuracy reached 0.4273 by epoch 15, while validation remains near chance.
- The policy checker decision after epoch 15 is `continue_short_baseline`, with 10 epochs left before the 25-epoch patience stop if validation does not improve.
- The pooled artifact dataset `kazmirfahrier/thesis-legacy-full-artifacts` has been refreshed from the epoch-15 checkpoint and is ready for resume from epoch 16.
- `kazmirfahrier/thesis-legacy-full-resume` was repushed as version 3 with an epoch-16 guard; that historical hop later ended at Kaggle's duration limit after epochs 16 and 17.
- The main-account version 3 guarded resume passed the epoch-16 guard, used a Kaggle Tesla P100, saved epochs 16 and 17, then stopped at Kaggle's max allowed execution duration.
- Latest pooled epoch-17 validation snapshot: accuracy 0.2470, balanced accuracy 0.2497, macro F1 0.2273, MCC -0.0003, ROC-AUC 0.5017, PR-AUC 0.2575. This is not a final result.
- Training accuracy reached 0.4603 by epoch 17, while validation remains near chance.
- The policy checker decision after epoch 17 is `continue_short_baseline`, with 8 epochs left before the 25-epoch patience stop if validation does not improve.
- The pooled artifact dataset `kazmirfahrier/thesis-legacy-full-artifacts` has been refreshed from the epoch-17 checkpoint and is ready for resume from epoch 18.
- `kazmirfahrier/thesis-legacy-full-resume` version 4 failed fast because Kaggle still mounted a stale epoch-15 copy of `kazmirfahrier/thesis-legacy-full-artifacts`; the epoch-18 guard prevented wasted training.
- A dedicated cache-busting artifact dataset, `kazmirfahrier/thesis-legacy-full-artifacts-epoch17`, was created from the verified local epoch-17 checkpoint tree.
- `kazmirfahrier/thesis-legacy-full-resume` version 5 failed fast because the embedded resume script did not auto-discover the new dedicated artifact slug, leaving no checkpoint synced into `/kaggle/working/thesis_session/thesis_legacy_full_dataset/train/last_checkpoint.pt`.
- `kazmirfahrier/thesis-legacy-full-resume` version 6 failed fast because Kaggle mounted the dedicated dataset somewhere other than the guessed `/kaggle/input/datasets/kazmirfahrier/thesis-legacy-full-artifacts-epoch17` path.
- `kazmirfahrier/thesis-legacy-full-resume` was repushed as version 7 with runtime `/kaggle/input` mount discovery and an epoch-18 guard.
- The main-account version 7 guarded resume passed the epoch-18 guard, used a Kaggle Tesla P100, saved epochs 18 and 19, then stopped at Kaggle's max allowed execution duration.
- Latest pooled epoch-19 validation snapshot: accuracy 0.2444, balanced accuracy 0.2468, macro F1 0.2326, MCC -0.0041, ROC-AUC 0.5058, PR-AUC 0.2586. This is not a final result.
- Epoch 18 briefly improved validation accuracy to 0.2545 and macro F1 to 0.2504, but this remains near chance and below the 0.30/0.30 extension threshold.
- Training accuracy reached 0.4889 by epoch 19, while validation remains near chance.
- The policy checker decision after epoch 19 is `continue_short_baseline`, with 6 epochs left before the 25-epoch patience stop if validation does not materially improve.
- A dedicated Niloy-account artifact dataset, `kazmirfahrierniloy/thesis-legacy-full-artifacts-epoch19`, was created from the verified local epoch-19 checkpoint tree.
- `kazmirfahrierniloy/thesis-legacy-full-resume` version 3 failed because the main-account private epoch-19 artifact dataset could not be attached to the Niloy kernel.
- `kazmirfahrierniloy/thesis-legacy-full-resume` version 4 reached a Tesla P100 and found the epoch-19 artifact, but failed before training because the wrapper passed an unsupported `--min-resume-epoch` argument to the bundled training script.
- `kazmirfahrierniloy/thesis-legacy-full-resume` was repushed as version 5 with the epoch-20 guard moved into the wrapper.
- The Niloy version 5 guarded resume passed the epoch-20 guard, used a Kaggle Tesla P100, saved epochs 20 and 21, then stopped at Kaggle's max allowed execution duration.
- Latest pooled epoch-21 validation snapshot: accuracy 0.2545, balanced accuracy 0.2563, macro F1 0.2495, MCC 0.0084, ROC-AUC 0.5062, PR-AUC 0.2586. This is not a final result.
- Training accuracy reached 0.5190 by epoch 21, while validation remains near chance and below the 0.30/0.30 extension threshold.
- The policy checker decision after epoch 21 is `continue_short_baseline`, with 4 epochs left before the 25-epoch patience stop if validation does not materially improve.
- A dedicated Lover-account artifact dataset, `kazmirfahrierlover/thesis-legacy-full-artifacts-epoch21`, was created from the verified local epoch-21 checkpoint tree.
- `kazmirfahrierlover/thesis-legacy-full-resume` was repushed as version 2 with an epoch-22 guard.
- The Lover version 2 guarded resume passed the epoch-22 guard, used a Kaggle Tesla P100, saved epochs 22 and 23, then stopped at Kaggle's max allowed execution duration.
- Epoch 22 produced the best recent validation snapshot so far: accuracy 0.2629, balanced accuracy 0.2640, macro F1 0.2584, MCC 0.0184. This is a small movement above chance, but still below the 0.30/0.30 extension threshold.
- Latest pooled epoch-23 validation snapshot: accuracy 0.2600, balanced accuracy 0.2613, macro F1 0.2564, MCC 0.0154, ROC-AUC 0.5132, PR-AUC 0.2648. This is not a final result.
- Training accuracy reached 0.5439 by epoch 23, while validation remains close to chance.
- The controlled policy checker decision after epoch 23 is `continue_short_baseline`, with 2 epochs left before the planned patience stop check unless validation crosses the 0.30/0.30 extension threshold.
- A dedicated B6-account artifact dataset, `b6uejhvvnmiwb/thesis-legacy-full-artifacts-epoch23`, was created from the verified local epoch-23 checkpoint tree.
- `b6uejhvvnmiwb/thesis-legacy-full-resume` was repushed as version 2 with an epoch-24 guard.
- The B6 version 2 guarded resume passed the epoch-24 guard, used a Kaggle Tesla P100, saved epochs 24 and 25, then stopped at Kaggle's max allowed execution duration.
- Latest pooled epoch-25 validation snapshot: accuracy 0.2629, balanced accuracy 0.2648, macro F1 0.2501, MCC 0.0206, ROC-AUC 0.5176, PR-AUC 0.2663.
- Training accuracy reached 0.5690 by epoch 25, while validation stayed close to chance and below the 0.30 accuracy / 0.30 macro-F1 extension threshold.
- The controlled policy checker decision after epoch 25 is `stop`: `epochs_since_best` is 25, `remaining_epochs_to_patience` is 0, and the validation extension threshold was not met.
- A final B6-account artifact dataset, `b6uejhvvnmiwb/thesis-legacy-full-artifacts-epoch25-final`, was uploaded from the verified local epoch-25 checkpoint tree. Kaggle accepted the upload; the private dataset may briefly show size `0` while Kaggle finishes processing the uploaded zip.
- Subject-wise fold 0 exists in `kazmirfahrier/thesis-7batch-artifacts`.
- Subject-wise fold 1 completed successfully on a Kaggle Tesla P100 after two GPU-compatibility fixes: setting `CUBLAS_WORKSPACE_CONFIG=:4096:8` and using `training.deterministic: false`.
- Subject-wise fold 2 completed successfully on a Kaggle Tesla P100.
- Subject-wise fold 3 completed successfully on a Kaggle Tesla P100 after rebuilding the Niloy runner to remove a stale deterministic config.
- Subject-wise fold 4 completed successfully on a Kaggle Tesla P100.
- The subject-wise holdout-model stage completed successfully on `b6uejhvvnmiwb/thesis-7batch-subjectwise-gpucompat-resume` version 1 using a Kaggle Tesla P100.
- The holdout-model validation snapshot is still chance-level: accuracy 0.25, balanced accuracy 0.25, macro F1 0.10, MCC 0.0, ROC-AUC 0.4959, PR-AUC 0.2583.
- The final subject-wise holdout-evaluation hop completed as `kazmirfahrier/thesis-7batch-gpucompat-runner` version 4.
- Final subject-wise holdout metrics are chance-level: accuracy 0.25, balanced accuracy 0.25, macro F1 0.10, MCC 0.0, ROC-AUC 0.4983, PR-AUC 0.2513.
- The subject-wise artifact dataset `kazmirfahrier/thesis-7batch-artifacts` was refreshed after holdout-evaluation completion and now has `next_stage: complete`.
- Corrected clip-window audit confirmed that the class folders already contain two 8-volume event windows per class/run. Cleaned clip configs now use `hrf_shift: 0`; applying positive HRF shift inside `ClipDataset` only discards valid clips.
- Corrected temporal ResNet subject-holdout and same-subject run-holdout diagnostics stayed at chance: accuracy `0.25`, balanced accuracy `0.25`, macro F1 `0.10`.
- A BatchNorm train=validation overfit probe on `sub-01`, run `1`, reached train accuracy/F1 `1.00`, but eval-mode train=validation accuracy reached only `0.50`, indicating a train/eval mismatch under tiny batches.
- A GroupNorm temporal ResNet follow-up did not fix the corrected clip path: train=validation eval accuracy stayed at `0.25` and macro F1 at `0.10`.
- A no-normalization tiny temporal CNN also failed to overfit the same 24 corrected clips in eval mode, staying at `0.25` accuracy and `0.10` macro F1.
- Non-neural corrected-clip spatial features do show local signal. On `sub-01`, run `1`, nearest-centroid on clip-mean spatial features reached `0.75` train=eval accuracy and `0.7083` leave-one-clip-out accuracy.
- Broader corrected-clip feature-transfer diagnostic across `sub-01` through `sub-08` used 1,152 clips. Within subject-run leave-one-clip-out reached accuracy `0.7613`, balanced accuracy `0.7613`, macro F1 `0.7619`, MCC `0.6824`.
- The same simple features did not transfer well: same-subject run holdout reached accuracy `0.2604`, macro F1 `0.2553`; subject holdout reached accuracy `0.3160`, macro F1 `0.2981`.
- Transductive domain-alignment probes show that run-specific nuisance structure is a major failure mode. Same-subject run holdout improved to accuracy `0.5729`, macro F1 `0.5634` with per-run standardization plus cosine nearest centroids. Subject holdout improved to accuracy `0.4896`, macro F1 `0.4807` with per-run centering plus cosine nearest centroids.
- A reduced full-cohort 62-subject diagnostic at `16 x 16 x 16` with one non-overlapping clip per event window produced the same pattern: raw run holdout accuracy `0.2621`, raw subject holdout accuracy `0.2542`; per-run centering plus cosine improved these to `0.5565` and `0.4667` respectively.
- Local rotation sweeps on the downloaded full-cohort reduced feature matrix confirmed the effect: all six held-out-run splits averaged `0.2655` raw accuracy vs `0.5228` after per-run centering plus cosine; six subject folds averaged `0.2609` raw accuracy vs `0.4818` after the same alignment.
- Class-wise inspection of the aligned full-cohort sweeps shows that the gain is not only one-class collapse: all four classes are above chance after per-run centering plus cosine. Forearm movements are usually the easiest class, while left-leg and upper-arm movements remain weaker and more variable.
- The corrected clip feature-transfer kernel version 12 completed and reproduced the rotating full-cohort reduced results from repo commit `2a7bbbe`: all six held-out-run splits averaged `0.5228` accuracy / `0.5216` macro F1 after per-run centering plus cosine; six subject folds averaged `0.4818` accuracy / `0.4783` macro F1 after the same alignment. Outputs were downloaded to `/Users/USER/Documents/New project/status_2026-06-13_clip_domain_alignment_v12_complete/`.
- The corrected clip feature-transfer kernel version 13 completed from repo commit `a310b54`. Outputs were downloaded to `/Users/USER/Documents/New project/status_2026-06-13_clip_domain_alignment_v13_complete/`.
- The diagnostic script now also includes train-only alignment probes that estimate centering/standardization statistics from training data only. These are the next key check for whether the run-centering effect can become a publishable supervised baseline rather than only a transductive test-time adaptation diagnostic.
- Official version 13 train-only alignment found only small gains: same-subject held-out-run cosine nearest-centroid accuracy rose from `0.2641` raw to at most `0.3185` with train-subject standardization, while subject holdout stayed near chance at roughly `0.2646` best. This confirms that the large transductive gains mostly require validation-domain run statistics.
- A local variance decomposition on the same full-cohort reduced feature matrix found that raw feature variance is overwhelmingly dominated by subject and subject-run identity: class eta-squared was effectively `0.0000`, subject was about `0.9851`, and subject-run was about `0.9971`. After subject-run centering, class eta-squared rose to `0.0068`, supporting the run/subject nuisance interpretation.
- The corrected clip feature-transfer kernel version 14 completed with `clip_window_stride=1`; outputs were downloaded to `/Users/USER/Documents/New project/status_2026-06-13_clip_domain_alignment_v14_stride1_complete/`. Dense clips restored strong within-run separability: within subject-run leave-one-clip-out accuracy `0.7478`, macro F1 `0.7478`.
- Dense raw transfer stayed near chance: rotating held-out-run raw cosine mean accuracy `0.2631`, and rotating subject-fold raw cosine mean accuracy `0.2611`.
- Dense target-run adaptation improved over the sparse run: per-subject-run centering plus cosine reached rotating held-out-run mean accuracy `0.5691` / macro F1 `0.5679`, and rotating subject-fold mean accuracy `0.5201` / macro F1 `0.5171`.
- Event-window voting over overlapping clips improved the same target-run adaptation to trial-level mean accuracy `0.5833` for held-out runs and `0.5312` for subject folds.
- Dense train-only alignment remained weak: same-subject held-out-run train-subject centering reached about `0.3212` accuracy, while subject holdout remained around chance.
- A local subject-run centering shrinkage sweep on version 14 peaked sharply at `alpha=1.0`; partial centering at `alpha=0.9` and over-centering at `alpha=1.1` both collapsed back near `0.34-0.37` trial-level accuracy. This supports the hypothesis that the dominant nuisance is an additive subject-run offset.
- Version 14 subject-difficulty analysis showed wide subject-level variation after target-run centering: worst subject-fold trial accuracies included `sub-52` at `0.1875` and `sub-42` at `0.2083`, while best subjects included `sub-30` at `0.8125`. Run-level variation was much smaller, suggesting the remaining blocker is subject robustness.
- The corrected clip feature-transfer kernel version 15 completed with target shape `24 x 24 x 24`, `clip_window_stride=1`; outputs were downloaded to `/Users/USER/Documents/New project/status_2026-06-13_clip_domain_alignment_v15_full24_stride1_complete/`.
- Compared with dense `16³`, dense `24³` improved target-run adaptation: held-out-run per-subject-run centering plus cosine rose from `0.5691` to `0.5897` clip accuracy, and subject-fold rose from `0.5201` to `0.5562`.
- Event-window voting with dense `24³` reached `0.6001` held-out-run trial accuracy and `0.5654` subject-fold trial accuracy under per-subject-run centering plus cosine.
- Higher resolution did not fix raw or train-only transfer. Raw cosine stayed near `0.26`; train-subject centering reached only `0.3387` on same-subject held-out-run and `0.2701` on subject holdout.
- Weak-subject behavior persisted at `24³`: `sub-52` remained very poor at `0.1667` subject-fold trial accuracy, while best subjects such as `sub-30` and `sub-62` reached `0.75`.
- Same-subject leave-one-run event-level classification after per-run centering averaged `0.5813`, but `sub-52` and `sub-42` remained very poor (`0.1875` and `0.2083`). Removing the 10 worst subjects only raised dense `24³` adapted subject-fold trial accuracy from `0.5652` to `0.6038`, so weak subjects are important but not the whole problem.
- The corrected clip feature-transfer kernel version 16 completed with target shape `32 x 32 x 32`, `clip_window_stride=1`; outputs were downloaded to `/Users/USER/Documents/New project/status_2026-06-13_clip_domain_alignment_v16_full32_stride1_complete/`.
- Full `32³` dense features preserved the same pattern: within subject-run leave-one-clip-out reached `0.7565` accuracy / `0.7566` macro F1, while raw rotating held-out-run and subject-fold cosine transfer remained near chance at `0.2628` and `0.2634` accuracy.
- Full `32³` per-subject-run centering plus cosine reached `0.5939` held-out-run clip accuracy / `0.5927` macro F1 and `0.5519` subject-fold clip accuracy / `0.5486` macro F1. Event-window voting raised this to `0.6052` held-out-run trial accuracy and `0.5608` subject-fold trial accuracy.
- Train-only alignment stayed weak at `32³`: same-subject held-out-run train-subject centering reached `0.3353` accuracy, while subject holdout stayed near chance at `0.2660`.
- The `32³` subject-difficulty pass reproduced the same weak-subject pattern: `sub-52` remained at `0.1875` subject-fold trial accuracy, followed by `sub-42` at `0.2708` and `sub-17`/`sub-63`/`sub-20` at `0.3333`.
- Spatial resolution appears to saturate. `32³` slightly improved held-out-run trial accuracy over `24³` (`0.6052` vs `0.6001`) but slightly reduced subject-fold trial accuracy (`0.5608` vs `0.5654`). The next bottleneck is therefore subject/run robustness, not another resolution increase.
- A dense `24³` event-level subject/run consistency audit collapsed the 8,928 overlapping clips into 2,976 event windows and found no malformed event groups or focus-subject event-count anomalies.
- The consistency audit ranked `sub-52` and `sub-42` as the clearest failures. Both had very low same-subject leave-one-run accuracy (`0.1875` and `0.2083`) and negative cross-run centroid margins (`-0.1678` and `-0.1641`), meaning their same-class templates are less stable across runs than competing wrong-class templates.
- Better subjects show the opposite pattern: `sub-30` reached `0.7708` leave-one-subject adapted event accuracy, `0.6250` same-subject leave-one-run accuracy, and a positive centroid margin of `0.2168`.
- A source BIDS event-window audit against OpenNeuro `ds004044` version `2.0.3` matched all extracted target-class window starts against source `events.tsv` onset/TR starts. Result: 62 subjects, 372 runs, repetition time `2.0`, and `0` anomalies. This rules out a broad target-class event-timing or extraction-window mismatch.
- A fast event-level model sweep tested whether richer linear classifiers can improve the dense `24³` target-run-centered feature baseline. They did not: cosine nearest centroids remained best at `0.5981` held-out-run event accuracy and `0.5669` subject-fold event accuracy. The best random-projection ridge models reached only `0.5346` and `0.4892`, respectively.
- A task-design-aware balanced assignment probe improved the target-run-centered event baseline by enforcing two predicted events per class within each unlabeled subject-run. Held-out-run event accuracy rose from `0.5981` to `0.6243`, and subject-fold event accuracy rose from `0.5669` to `0.5826`.
- Pseudo-centroid refinement using those balanced target-run assignments did not improve the result. The best run-holdout pseudo variant reached `0.6240`, and subject-fold pseudo variants were at or below the plain balanced assignment result. Balanced assignment is useful as a final design constraint, but its pseudo-labels are not reliable enough to move class prototypes.
- Subject-level balanced-assignment effects are mixed. It helps some subjects, including `sub-54` (`0.3542` to `0.4375`) and `sub-62` (`0.7083` to `0.7500`), but hurts others, including `sub-52` (`0.1667` to `0.1458`), `sub-63` (`0.4167` to `0.3125`), and `sub-20` (`0.3958` to `0.3333`).
- A score-penalty-gated balanced assignment sweep did not beat full balanced assignment. Conservative gates improved over independent argmax but peaked below or equal to full balance: subject-fold `0.5826`, held-out-run `0.6243`.
- A wider subject-level balanced assignment, enforcing equal class counts across all available target runs for a subject, also did not beat per-run balancing. Subject-fold accuracy reached `0.5746`, above independent argmax `0.5669` but below per-subject-run balancing `0.5826`.
- A subject-run QC sweep found a more useful gate: apply balanced assignment only when independent predictions have class-count L1 imbalance of at least `4`. This produced the best current subject-fold event result, `0.5877` accuracy / `0.5876` macro F1, while the held-out-run mean dropped slightly to `0.6200`. The signal is modest but suggests that balancing is most helpful when independent predictions visibly violate the known run design.
- An event-error anatomy pass found that the adapted features are much better at coarse motor grouping than exact 4-class discrimination. Under the imbalance-gated subject-fold rule, leg-vs-arm accuracy is `0.8411`, while exact leg-pair and arm-pair accuracy are only `0.5860` and `0.5887`. The largest confusion pairs are within anatomical groups: forearm to upper arm (`203`), right leg to left leg (`202`), left leg to right leg (`175`), and upper arm to forearm (`175`).
- The same error anatomy pass found timing/order effects. Event ordinal `0` is weakest at `0.5027` accuracy and ordinal `6` is next weakest at `0.5269`, while ordinals `1` and `2` reach `0.6317`. First class occurrences are slightly easier than second occurrences (`0.5981` vs `0.5766`), but the larger issue is specific run-position/context effects rather than a simple repetition effect.
- A deployable two-stage hierarchical centroid classifier did not improve exact subject-fold accuracy (`0.5618`) over flat four-class centroids (`0.5669`). However, an oracle-coarse diagnostic that uses the true leg-vs-arm group before within-pair classification reached `0.6767`, so there is headroom if future methods can preserve coarse grouping while improving within-pair separation.
- A clip-offset sweep found that averaging all three overlapping clips per event was diluting signal. Using only the latest available clip offset (`offset 2`) improved independent subject-fold event accuracy from `0.5669` to `0.6022` and held-out-run accuracy from `0.5981` to `0.6425`.
- Combining `offset 2` with the task-design balance constraint produced the best current event-level result: held-out-run accuracy `0.6851` with always-balanced assignment, and subject-fold accuracy `0.6376` with imbalance-gated balancing (`0.6370` with always-balanced assignment). Coarse leg-vs-arm subject-fold accuracy reached `0.8811` with offset-2 always-balanced assignment.
- A coarse temporal-weight sweep over offsets `0`, `1`, and `2` found that no mixture beat pure `offset 2`. Adding 25% of offset `1` reduced subject-fold balanced accuracy from `0.6370` to `0.6205`, and adding 25% of offset `0` reduced it to `0.6088`. The current evidence therefore favors selecting the late clip rather than averaging or blending offsets.
- Offset-2 error anatomy shows the same failure modes, just at a better operating point. Imbalance-gated subject-fold exact accuracy is `0.6371`, leg-vs-arm accuracy is `0.8726`, and residual errors are still mostly within anatomical pairs. Event ordinal `0` remains weakest but improves from `0.5027` to `0.5457`; ordinal `3` becomes strongest at `0.7070`. The worst subjects remain `sub-52`, `sub-42`, `sub-17`, and `sub-27`.
- An offset-2 subject/run consistency audit splits weak subjects into different failure types. `sub-52` and `sub-42` remain internally inconsistent, with low same-subject leave-one-run accuracy (`0.2292` and `0.1667`) and negative centroid margins (`-0.1686` and `-0.1711`). By contrast, `sub-17` and `sub-20` have positive margins (`0.1206` and `0.0565`) and usable same-subject leave-one-run accuracy (`0.6042` and `0.6250`) despite weak leave-one-subject accuracy (`0.3125` and `0.3958`), suggesting cohort mismatch rather than corrupted internal run structure.
- A labeled subject-calibration curve confirms that cohort-mismatched subjects can often be rescued by personalization. With offset-2 features and balanced assignment, source-only leave-one-subject accuracy is `0.6344`; blending in one labeled calibration run from the target subject at `alpha=0.25` raises accuracy to `0.6681`, two runs to `0.6939`, three runs to `0.7093`, and five runs to `0.7224`. This is not a zero-shot result, but it is the strongest full-cohort event-level protocol so far under an explicit calibration assumption.
- A validation-selected calibration variant keeps most of that gain without choosing `alpha` from the held-out run labels. Using leave-one-calibration-run selection, balanced assignment reaches `0.6873` with two calibration runs, `0.7026` with three, and `0.7151` with five. Most selected splits still choose `alpha=0.25`, which supports the earlier fixed-blend result.
- Calibration supports the weak-subject taxonomy. `sub-17` improves from `0.2917` source-only balanced accuracy to `0.7500` with five calibration runs, `sub-20` from `0.4792` to `0.7083`, `sub-27` from `0.3333` to `0.7708`, and `sub-63` from `0.3958` to `0.6875`. `sub-52` and `sub-42` remain poor, so they need QC/repair/exclusion analysis rather than ordinary personalization.
- A naive unlabeled version of subject adaptation did not recover the labeled calibration gain. Pseudo-labeling target-subject calibration runs with the source model and balanced assignment produced calibration pseudo-labels around `0.6344` accuracy, but blending those pseudo-centroids back into the source model lowered held-out-run accuracy. The best unlabeled pseudo-subject blend reached only `0.5995`, below source-only balanced assignment at `0.6344`.
- A saved-feature QC audit was added because local raw motion/confound files were not present. The audit measures per-run same-class versus different-class cosine geometry and within-run leave-one-event accuracy after offset-2 subject-run centering. It shows that QC risk is run-specific, not just subject-wide: `sub-52` has poor runs `1`, `3`, `4`, and `5` but usable runs `2` and `6`; `sub-42` has catastrophic runs `2` and `4` but stronger runs `5` and `6`. Other subjects also show weak internal geometry, especially `sub-54`, `sub-63`, and `sub-20`, while stable comparison subject `sub-62` has positive same-minus-different geometry in all six runs.
- A targeted source-level raw BOLD audit then downloaded five checksum-verified OpenNeuro runs: failed `sub-42/run-02` and `sub-52/run-03`, stronger within-subject controls `sub-42/run-05` and `sub-52/run-02`, and stable comparator `sub-62/run-03`. Median temporal SNR and DVARS spike burden did not separate failed from usable runs; for example, stable `sub-62/run-03` had the highest spike fraction (`0.0991`) but positive offset-2 class geometry, while failed `sub-52/run-03` had a low spike fraction (`0.0172`) but strongly negative class geometry.
- The raw audit identified linear run-position drift as a major nuisance. Removing only a linear event-time component substantially repaired within-run class geometry: at offset 2, `sub-42/run-05` rose from `-0.070` same-minus-different cosine / `0.50` leave-one-event accuracy to `0.923` / `0.875`; `sub-52/run-03` rose from `-0.424` / `0.25` to `0.142` / `0.375`. Catastrophic `sub-42/run-02` improved but remained weak, so detrending is a repair, not a universal QC cure.
- Applying the same unlabeled linear event-time detrending to the full offset-2 saved-feature cohort produced the strongest zero-label adaptation diagnostic so far. Held-out-run independent accuracy rose from `0.6425` to `0.7050` and balanced accuracy from `0.6851` to `0.7655`. Subject-fold independent accuracy rose from `0.6022` to `0.6661`, while always-balanced assignment rose from `0.6370` to `0.7176`; coarse leg-vs-arm accuracy reached `0.9284`.
- The detrending gain is specific to the true run timeline. Five within-run shuffled-time controls produced only `0.5808-0.5934` subject-fold balanced accuracy, below the non-detrended `0.6370` baseline. Quadratic detrending also hurt (`0.6355` subject-fold balanced), showing that indiscriminate nuisance removal is not sufficient. Linear detrending improved independent subject accuracy for `54/62` subjects and balanced accuracy for `52/62`.
- Offset 2 remains the best available clip after linear detrending. Subject-fold balanced accuracy is `0.5842` at offset 0, `0.6574` at offset 1, and `0.7176` at offset 2.
- Linear detrending and labeled subject calibration are complementary. In the leave-one-subject calibration protocol, detrended source-only balanced accuracy is `0.7204`; fixed `alpha=0.25` calibration reaches `0.7366` with one labeled run, `0.7650` with two, `0.7821` with three, and `0.7984` with five. Validation-selected alpha retains `0.7957` with five runs.
- The combined result sharpens the subject taxonomy. Five-run validation-selected calibration reaches `0.8542` for `sub-17`, `0.8750` for `sub-27`, and `0.7500` for `sub-63`, but `sub-42` remains `0.2083` and `sub-52` remains `0.2292`. Temporal nuisance removal and personalization repair different failure modes, while the residual catastrophic subjects still need run exclusion/repair analysis.
- A post-detrend run-QC policy sweep shows that simple label-aware run exclusion is not the next major gain. Filtering low-QC runs from training only slightly lowers held-out-run balanced accuracy (`0.7655` keep-all vs `0.7651` after dropping the bottom 5% by within-run leave-one-event accuracy) and subject-fold balanced accuracy (`0.7176` vs `0.7165`). Oracle validation filtering gives only a small subject-fold gain (`0.7224`) while dropping about 4% of events. This suggests the main remaining problem is not broadly poisoned training runs, but target-domain mismatch, fine-grained class ambiguity, and a smaller set of special failures.
- A detrended hierarchy sweep confirms that naive coarse-to-fine routing is not enough. Predicted leg-vs-arm then pairwise classification stays near flat independent subject-fold accuracy (`0.6659` vs `0.6661`), and fused hierarchical balanced assignment stays below flat balanced assignment. Even oracle-coarse pairwise classification only reaches `0.7238` subject-fold exact accuracy, barely above flat balanced `0.7176`, despite perfect coarse routing. The bottleneck is therefore fine within-pair representation/alignment, not merely leg-vs-arm routing.
- Continuous denoised BOLD extraction was reproduced exactly for five targeted runs. Rebuilding the original transform directly from OpenNeuro derivatives (`native -> 100³ z-score -> 24³ z-score`) matched every saved offset-2/length-6 event feature with mean cosine effectively `1.0` and mean relative RMSE around `6.3e-8`.
- A five-run continuous-window candidate sweep suggests that later/shorter and later/longer windows may improve on the canonical onset+2 through +7 window after linear detrending. Offset `4`, length `2` reached the best mean within-run leave-one-event accuracy (`0.85`), while offset `3`, lengths `6-8` produced the strongest mean class geometry. This is candidate generation only because the five runs were selected for QC contrast.
- The fixed CPU-only full-cohort continuous-window Kaggle validation (`b6uejhvvnmiwb/thesis-continuous-window-full-cohort`, version 2) completed all 62 subjects, 372 runs, and 2,976 events. Outputs are in `/Users/USER/Documents/New project/status_2026-06-26_continuous_window_full_cohort_complete/`.
- Full-cohort testing confirms that the earlier five-run temporal lead was real. The best pre-specified window is onset offset `3`, length `8`: held-out-run balanced accuracy is `0.7960` and subject-fold balanced accuracy is `0.7421`, improving on canonical offset `2`, length `6` at `0.7655` and `0.7176`. Independent subject-fold accuracy also rises from `0.6661` to `0.6966`.
- A nested training-only pair-specific voxel-selection experiment on offset `3`, length `8` improves the deployable fused balanced rule to `0.8028` held-out-run and `0.7643` subject-fold balanced accuracy. Every subject fold improves over the all-voxel balanced baseline, by `0.0095-0.0341` absolute.
- Pair-specific selection is spatially selective rather than a disguised all-voxel model. Subject folds choose `512-2,048` leg-discrimination voxels and `1,024-2,048` arm-discrimination voxels, with low selected-map overlap. The oracle-coarse diagnostic reaches `0.7743` subject-fold accuracy, leaving only about one percentage point between the deployable fused result and the true-coarse ceiling.
- Five repeated shuffled subject partitions (30 outer folds, with all feature and fusion choices nested inside training data) reproduce the pair-selection gain: mean subject-fold balanced accuracy is `0.7621` versus `0.7451` for the all-voxel baseline. All five seeds improve on average; 22 folds improve, one ties, and seven regress. The method is robust at cohort level but is not guaranteed to help every held-out subject group.
- Repeated-CV map stability is substantial: leg selections have mean pairwise Jaccard `0.361`, with 254 resized-grid voxels selected in at least 80% of folds; arm selections have Jaccard `0.444`, with 777 voxels selected in at least 80%. These are 24³ array coordinates, not affine-aware anatomical coordinates.
- Per-subject repeated-CV deltas identify a new mismatch group. `sub-12` improves from `0.775` to `0.925`, `sub-47` from `0.742` to `0.871`, and `sub-63` from `0.413` to `0.500`; `sub-68` consistently regresses from `0.600` to `0.425`, followed by `sub-25`, `sub-49`, `sub-26`, and `sub-37`. Pair-specific selection is a cohort improvement but needs subject-mismatch detection or adaptation.
- Leave-one-subject window profiles show genuine HRF/timing heterogeneity. Relative to canonical `2:6`, global `3:8` improves 33 subjects, ties 12, and harms 17. An oracle per-subject window adds `0.048` mean balanced accuracy over global `3:8` and finds a better alternative for 40/62 subjects; this is diagnostic headroom, not deployable performance.
- Nested cohort-level window selection across the same 30 repeated outer folds chooses `3:8` in 25 folds, `3:6` in four, and `5:4` in one. Nested selection averages `0.7426` versus fixed `3:8` at `0.7451`, so full-cohort window-selection optimism is only about `0.0025`. Fixed `3:8` remains the defensible cohort default.
- Timing explains only part of the pair-regression group. `sub-68` prefers `6:2` (`0.708` vs `0.625` at `3:8`), but `sub-25`, `sub-26`, `sub-37`, and `sub-49` are already best or tied at `3:8`; their pair-feature regressions remain spatial/domain mismatch cases.
- A leakage-safe unlabeled subject gate did not improve pair selection. Cross-fitted ridge gating reaches `0.7614` subject-fold balanced accuracy versus `0.7621` for always using the pair model; a fixed-zero gate reaches `0.7604`. The oracle per-subject flat/pair choice is `0.7805`, but the learned gate selects pair for `98.4%` of held-out subject observations and predicts model gain at approximately chance.
- Gate-signal auditing shows why confidence gating fails. Subject-mean predicted versus actual pair gain is negatively correlated (`r=-0.211`); the strongest individual signal, pair-minus-flat margin, has only `r=0.241`. `sub-68` is confidently wrong under the pair model, so lower entropy and larger margins are not reliable mismatch indicators.
- Nested flat/pair score ensembling is also effectively exhausted. It reaches `0.7624`, only `0.0003` above always-pair, and inner folds select pure pair in 21/30 splits. Even oracle blend-weight selection reaches only `0.7708`, below the oracle subject-choice ceiling.
- Re-running labeled subject calibration on the validated `3:8` window raises the personalization ceiling. Fixed `alpha=0.25` balanced accuracy is `0.7595` with one run, `0.7887` with two, `0.8038` with three, `0.8149` with four, and `0.8175` with five. Calibration-only alpha selection safely retains `0.7837`, `0.7968`, `0.8050`, and `0.8112` with two through five runs.
- The `3:8` calibration result improves on canonical `2:6`: prior five-run fixed/validated results were `0.7984`/`0.7957`, versus `0.8175`/`0.8112` now. `sub-17`, `sub-20`, `sub-26`, `sub-27`, and `sub-63` all reach `0.708-0.875` with five-run validation-selected calibration, while `sub-42` remains `0.1875` and `sub-52` `0.25`.
- A run-to-run class-correspondence audit confirms that `sub-42`/`sub-52` are not explained by one consistent label swap. Identity class matching is optimal in only `1/15` run pairs for `sub-42` and `0/15` for `sub-52`, with mean identity-class fractions `0.283` and `0.267`. Their most common alternative permutations occur in only `26.7%` and `13.3%` of run pairs.
- Same-subject leave-one-run accuracy is `0.188` for `sub-42` and `0.146` for `sub-52`. Even a global oracle label permutation raises these only to `0.438` and `0.479`, while stable `sub-30` has `0.875` leave-one-run accuracy and identity matching is optimal in `14/15` run pairs. The catastrophic subjects have changing run-level class correspondence, not a stable relabeling error.
- Event-level cross-run matching rules out event ordinal as the alternative organizing signal. Optimal matches preserve motor class only `0.258` of the time for both `sub-42` and `sub-52` (near the `0.25` chance level). Ordinal preservation is `0.092` for `sub-42` and `0.167` for `sub-52`, versus ordinal chance `0.125`; neither subject reliably aligns by class or run position.
- Forcing same-class event matching costs substantially more similarity for `sub-42`/`sub-52` than stable subjects: mean class-constraint similarity gaps are `0.186` and `0.153`, versus `0.028` for `sub-30` and `0.029` for `sub-62`. The residual failure is therefore broader run-varying spatial/acquisition instability, not unremoved ordinal drift.
- Remote NIfTI-header auditing across raw, preprocessed T1w, and denoised T1w images rules out affine/orientation/header mismatch. Every subject has identical run shapes, voxel sizes, qform/sform matrices, and axis codes within each stage; no duplicate S3 objects were found. One packaging anomaly exists: `sub-42/run-05` preprocessed BOLD is `float32` while every other sampled preprocessed run is `int16`, but run 5 is comparatively usable and its denoised output is normal.
- Streaming all six denoised runs for `sub-42`, `sub-52`, and stable `sub-62` rules out gross registration/coverage failure. Mean mask Dice is `0.970`, `0.969`, and `0.969`, and mean temporal-mean-map correlation is `0.994`, `0.996`, and `0.995`. The failures instead have lower variance-map consistency (`0.796`, `0.839`, vs `0.879`) and larger mean coverage-center shifts (`0.299 mm`, `0.624 mm`, vs `0.113 mm`).
- Across 45 run pairs, variance-map correlation moderately tracks identity-class correspondence (`r=0.374`, rank `0.498`) and center shift tracks it negatively (`r=-0.315`, rank `-0.454`). These associations are not stable within each failed subject and should be treated as clues rather than causes.
- Preprocessed-versus-denoised event geometry rules out the custom denoising derivative as the failure source. Denoising improves detrended same-minus-different geometry in all six targeted runs and never lowers leave-one-event accuracy. `sub-42/run-02` is already weak after fMRIPrep (`0.131` geometry / `0.375` accuracy), while denoising modestly improves it (`0.152` / `0.500`).
- Image-derived raw-BOLD motion proxies now cover all six runs of catastrophic `sub-42`/`sub-52` and stable `sub-30`/`sub-62`. Gross motion does not identify failure: mean phase-FD p95 is `0.089`, `0.067`, `0.054`, and `0.086 mm`, respectively, while `sub-52` is both the quietest mover and the worst cross-run classifier. Motion-only leave-one-run accuracy is `0.333`, `0.188`, `0.479`, and `0.354`; task-linked motion is insufficient to reproduce neural classification.
- A global association between motion-template and neural-template similarity (`r=0.651`) is a between-subject confound. Within-subject correlations are only `0.269`, `0.249`, `0.226`, and `-0.094` for `sub-30`, `sub-42`, `sub-52`, and `sub-62`, with inconsistent class-correspondence signs.
- Train-only nuisance regression initially reduced stable accuracy at ridge `10` (`sub-30`: `0.875` to `0.604`; `sub-62`: `0.833` to `0.354`), and exact pairing mattered versus 50 within-run shuffles (`p=0.0196`). This was class confounding, not generic residual motion: after removing each class mean from motion within each run, stable accuracy remains `0.917` and `0.833`, while `sub-42`/`sub-52` are not rescued. Repetition-level excess motion is therefore not the failure mechanism.
- Targeted raw QC now covers the prespecified weak runs from `sub-54`, `sub-63`, and `sub-20`. Linear event-time detrending repairs `sub-54/run-01` and `run-04` to best-window geometry `0.484/0.529` and `0.625` leave-one-event accuracy, and repairs `sub-63/run-01` to `0.566/0.500`. It does not rescue `sub-54/run-06` (`0.001/0.125`), `sub-63/run-04` (`-0.034/0.500`), or `sub-20/run-03` (`-0.073/0.125`) under any tested window.
- Full six-run image-derived motion for `sub-20`, `sub-54`, and `sub-63` rejects a common motion threshold. Mean phase-translation p95 is only `0.056`, `0.044`, and `0.074 mm`; the quiet `sub-20/run-03` is the weakest targeted raw run, while `sub-54`'s more displaced early runs are more repairable than its quiet late failures. Pooled within-subject-centered correlations between detrended event geometry and phase-FD, center-FD, and DVARS p95 are only `-0.197`, `-0.350`, and `-0.249`, with inconsistent subject-specific signs.
- Cross-run class correspondence was swept over all six saved windows. `sub-42` remains `0.167-0.271` and `sub-52` `0.146-0.250`, with identity-optimal run-pair fractions no higher than `0.133` and exactly `0.0`, respectively. Stable `sub-30` remains `0.875-0.958` and `sub-62` `0.625-0.833`. The catastrophic instability is not repaired by shifting or shortening the response window.
- Full-cohort response decomposition shows that `sub-42`/`sub-52` are not weak or artifact-like within individual runs. Their within-run repeat cosine (`0.430`/`0.414`), event-centroid RMS (`0.0149`/`0.0116`), spatial concentration, and edge energy are comparable to stable controls. The failure is specifically directional across runs: own-other-run identity similarity is negative (`-0.071`/`-0.049`) versus `0.473` for `sub-30` and `0.440` for `sub-62`.
- The original experiment code independently validates the fixed numeric labels: IDs `1-12` map to toe, ankle, left leg, right leg, forearm, upper arm, wrist, finger, eye, jaw, lip, and tongue. Randomization changes task order only, not the code-to-task mapping.
- The dataset authors' official six-run HCP/Ciftify GLM independently reproduces the same anomaly. `sub-52` and `sub-42` rank worst and second-worst of all 62 subjects for leave-subject-out four-class topographic alignment (`-0.093` and `-0.027`; third-worst is `0.265`), while `sub-30`/`sub-62` are `0.642`/`0.640`. Their class-centered GLM map RMS is also bottom-two (3.2nd and 1.6th percentiles), although mean positive z-stat is not abnormally low.
- Both official GLMs share an oracle class cycle `[0,2,3,1]`, but applying that fixed repair to run-level predictions reaches only `0.271` for `sub-42` and `0.250` for `sub-52`. The subjects are independently verified data/response outliers, not examples of a recoverable fixed label swap.
- Repeated nested predictions were re-aggregated by subject with subject-level bootstrap intervals. The strongest selected-pair fused model is `0.7622` accuracy across all 62 subjects (95% bootstrap interval `0.7207-0.8000`) and `0.7783` across the prespecified 60-subject QC stratum (`0.7437-0.8106`), a modest `+0.0161` change. `sub-42` and `sub-52` average `0.325` and `0.233`; the primary result is not dependent on hiding them.
- A nested spatial-scale sweep shows that one scale should not serve every decision. Universal `2x2x2` pooling does not improve repeated deployable accuracy (`0.7615` versus native `0.7626`), but pooled/smoothed features improve within-leg and within-arm discrimination while native features preserve the coarse leg-versus-arm boundary.
- The resulting multi-scale hierarchy uses native `24^3` features for a training-only selected coarse gate and label-free `3x3x3` local smoothing for separately selected leg and arm specialists. A hard balanced decoder applies the known block design (four leg/four arm and two events per exact class per run) without using test labels.
- The multi-scale model reaches `0.8201` mean accuracy over 30 repeated nested subject folds and `0.8269` on the untouched fixed partition, versus `0.7626`/`0.7643` for the previous native model. It improves `29/30` repeated folds with one tie; the paired gain is `+0.0575` with bootstrap interval `+0.0472` to `+0.0673`.
- Subject-averaged performance is `0.8207` across all 62 subjects (95% subject-bootstrap interval `0.7839-0.8536`) and `0.8390` in the 60-subject QC stratum (`0.8142-0.8640`). Coarse leg-versus-arm accuracy rises to `0.9664`, while perfect coarse assignment gives a balanced exact-class ceiling of `0.8495`.
- Coarse selection is sparse and stable: inner folds choose `64-1024` of `13,824` native voxels, most often `128`. Thirteen top coordinates recur in all 30 outer folds, none lie in the outer two-voxel shell, and representative world locations form a superior medial motor cluster around `x=-6..13, y=-27..-13, z=52..64 mm` plus an inferior bilateral cluster near `z=-21 mm`.
- Variance-aware coarse classifiers improve this hierarchy further. Nested diagonal LDA reaches `0.8266` repeated hard-balanced accuracy, a paired `+0.0064` over cosine coarse gating (95% fold-bootstrap interval `+0.0031` to `+0.0100`).
- Regularized full-covariance LDA is the new strongest coarse gate. It is selected in `28/30` repeated outer folds and raises repeated hard-balanced accuracy to `0.8363`; the paired gain over diagonal LDA is `+0.0098` (95% fold-bootstrap interval `+0.0055` to `+0.0147`), with all five seeds improving. The untouched fixed partition reaches `0.8388`.
- Subject-averaged full-covariance performance is `0.8366` across all 62 subjects (95% subject-bootstrap interval `0.8001-0.8686`) and `0.8551` in the 60-subject QC stratum (`0.8306-0.8788`). Independent decoding is `0.7715` overall and `0.7878` in the QC stratum.
- Full-covariance coarse accuracy is `0.9812`, versus an oracle-coarse exact-class ceiling of `0.8495`. The remaining oracle gap is only about `0.0132`; within-pair discrimination is now the dominant limitation. Outer pair accuracy is `0.8312` for leg classes but only `0.7370` for arm classes.
- Nested covariance-aware pair specialists resolve part of that limitation. Full-covariance LDA is selected for both leg and arm in all 30 repeated folds, raising pair accuracy to `0.8721` and `0.7723`, respectively.
- The resulting softly fused balanced hierarchy is the new strongest model: repeated nested balanced accuracy `0.8622`, fixed-partition accuracy `0.8720`, and subject-averaged all-62 accuracy `0.8627` (95% subject-bootstrap interval `0.8267-0.8931`). The 60-subject QC sensitivity estimate is `0.8818` (`0.8597-0.9026`).
- Relative to covariance-aware coarse gating with cosine pair specialists, the paired repeated-fold gain is `+0.0261` (95% fold-bootstrap interval `+0.0185` to `+0.0342`), with 28 wins and two losses. Every repeated-CV seed improves. Independent decoding rises from `0.7713` to `0.8120` (`0.8123` by subject; QC `0.8293`).
- Oracle coarse routing with the new pair specialists reaches `0.8707`, leaving less than one percentage point between the deployable soft hierarchy and the supervised routing ceiling. Remaining errors are principally fine-grained within-pair discrimination and the two independently verified response outliers, not gross leg-versus-arm localization.
- Expanding the full-covariance pair search from 512 to 1,024 features improves repeated softly fused accuracy again, from `0.8622` to `0.8752`. The paired gain is `+0.0130` (95% fold-bootstrap interval `+0.0076` to `+0.0182`), with all five seeds positive; fixed-partition accuracy is `0.8759`.
- The 1,024-cap subject-averaged result is `0.8757` across all 62 subjects (95% subject-bootstrap interval `0.8402-0.9060`) and `0.8941` in the 60-subject QC stratum (`0.8715-0.9152`). Independent decoding is `0.8248` fold-averaged and `0.8250` subject-averaged (`0.8419` QC).
- Pair accuracy reaches `0.8754` for leg and `0.7955` for arm, and oracle coarse routing reaches `0.8845`. The arm branch still selects 1,024 features in 29 of 30 folds, so one bounded larger-cap screen is justified; this is a capacity diagnostic, not permission to abandon nested subject validation.
- The bounded 2,048-feature follow-up does not justify further scaling. Repeated fused accuracy is `0.8773`, only `+0.0021` over the 1,024-cap model, with a paired 95% interval spanning `-0.0020` to `+0.0062`; independent and oracle comparisons are also inconclusive, two seeds regress, and runtime roughly doubles. Keep 1,024 as the validated operating point.
- Arm-specific spatial-scale controls are negative under full-covariance LDA. Replacing `3x3x3` smoothing only in the arm branch with `2x2x2` pooling lowers fixed arm-pair accuracy from `0.8045` to `0.7872` and independent exact accuracy from `0.8222` to `0.8138`; native arm voxels lower fused accuracy to `0.8566`. Keep `smooth_3` for both pair specialists.
- Pair-specific temporal controls also preserve `offset 3, length 8`. Canonical `2:6` lowers fixed fused accuracy to `0.8482` and arm-pair accuracy to `0.7903`; shorter `3:6` is nearly neutral in fused decoding but lowers both leg and arm pair accuracy (`0.8547`/`0.8004` versus `0.8648`/`0.8045`). The longer `3:8` integration remains the validated window.
- Repeated-prediction residual decomposition finds 19 arm-specific subjects, two leg-specific subjects, 39 mixed/mild cases, and only two global failures (`sub-42`, `sub-52`). Mean subject-level exact, leg-pair, and arm-pair accuracy are `0.8757`, `0.9237`, and `0.8277`.
- Official-GLM identity similarity correlates with exact accuracy across all subjects (`r=0.628`) but collapses to `r=0.168` in the 60-subject QC stratum; its QC correlation with arm accuracy is only `0.146`. The catastrophic pair drives the global association, while residual arm weakness is a branch-specific transfer problem rather than ordinary low topographic quality.
- A leakage-safe labeled arm-calibration positive control keeps source feature ranking/covariance fixed and blends only target-subject forearm/upper-arm means from runs other than the evaluation run. Source-only balanced arm accuracy is `0.8414`; validation-selected blending reaches `0.8464`, `0.8621`, `0.8661`, and `0.8804` with two through five calibration runs.
- Five-run calibration improves subject-level arm accuracy by `+0.0390` overall (95% subject-bootstrap interval `+0.0108` to `+0.0699`) and `+0.0333` in the 60-subject QC stratum (`+0.0069` to `+0.0625`). The post-hoc arm-specific subgroup gains `+0.0833` (`+0.0132` to `+0.1535`), but that subgroup estimate is diagnostic because it was defined from prior arm errors.
- One labeled run is insufficient for universal calibration: even the alpha chosen from all other subjects is `0.1` and lowers cohort arm accuracy to `0.8247`, although it helps some weak-arm subjects. Two-run improvement is inconclusive; three runs are the earliest plausible operating point, and five runs provide the clear positive ceiling.
- A leakage-safe one-run calibration gate uses labeled calibration-run source accuracy and chooses its threshold from all other subjects. It consistently selects `0.5`, applies the light `alpha=0.1` update to 29% of cases, and raises balanced arm accuracy from `0.8414` to `0.8462`; however, the subject-bootstrap gain is only `+0.0048` with interval `-0.0081` to `+0.0196`. Keep it as an inconclusive baseline, not a solved deployment rule.
- Nested multi-window arm representations test `3:8` alone against concatenation with `3:6`, `2:6`, or both. The selector keeps `3:8` in four of six fixed folds and chooses `3:8 + 2:6` twice, but selected balanced arm accuracy is `0.8316` versus `0.8354` for a fold-matched `3:8` baseline; independent accuracy falls from `0.8045` to `0.7956`. Reject naive temporal concatenation.
- Structured temporal features reconstruct the exact two-volume late tail from overlapping means and test amplitude-plus-tail/contrast representations. Tail variants are selected in four of six folds but still score `0.8342` balanced versus `0.8354` baseline and reduce independent accuracy by `0.0085`. Inner-fold tail structure does not transfer to outer subjects.
- Diagonal QDA tests nonlinear class-specific voxel variance against full LDA. Inner selection chooses full LDA for both leg and arm in every fixed fold, reproducing the baseline exactly. Class-dependent diagonal variance adds no useful transferable information.
- Continuous temporal-basis extraction is now implemented for the next representation lane. `scripts/run_continuous_temporal_basis_full_cohort.py` streams OpenNeuro denoised BOLD and writes compact per-event maps for mean, linear slope, quadratic curvature, early-vs-late contrast, tail-vs-body contrast, and concatenated basis views.
- The corresponding nested arm evaluator, `scripts/run_temporal_basis_arm_representation.py`, compares temporal-basis representations against a fold-matched mean-only baseline using training-subject-only selection. A synthetic smoke test correctly selected `mean_plus_linear` when the fake arm signal was placed only in the within-event slope component.
- The Kaggle temporal-basis extraction completed all 62 subjects for fixed `3:8`; outputs were downloaded to `/Users/USER/Documents/New project/status_2026-07-10_temporal_basis_full_cohort_complete/`. The subject checkpoints contain all expected basis keys and total about `1.7 GB`.
- Repeated nested arm-basis selection is neutral: selected temporal representations average `0.8357` balanced arm accuracy versus `0.8358` for fold-matched mean-only, with paired split-level difference approximately `-0.0001` and bootstrap interval `-0.0098` to `+0.0086`. Independent arm accuracy also falls slightly (`0.7923` versus `0.7942`).
- Evaluating each temporal representation separately shows only one borderline lead: `mean_plus_tail` reaches `0.8452` balanced arm accuracy versus `0.8358` mean-only, but its paired interval still brushes zero and independent accuracy drops. `dynamic_only` is clearly poor at `0.6962`.
- A focused full-hierarchy test that keeps coarse and leg branches on the validated mean representation while using `mean + tail_vs_body` for the arm branch is not a meaningful improvement. Repeated fused balanced accuracy is `0.8766` versus `0.8752` baseline, paired difference `+0.0014` with interval crossing zero; independent exact accuracy drops and mean arm-pair accuracy falls from `0.7955` to `0.7910`.
- Full-hierarchy labeled subject calibration now reproduces the saved zero-label baseline exactly under like-for-like fold weighting (`0.875164`). It refits feature rankings, covariance, coarse models, and hierarchy weights on source subjects only; target labels from runs other than the evaluation run update pair-class means.
- Restricting calibration to the weaker arm branch gives a real exact four-class gain. Calibration-only leave-one-run-out alpha selection reaches subject-averaged balanced accuracy `0.8793`, `0.8861`, `0.8892`, and `0.8913` with two through five labeled runs, versus source-only `0.8757`. The paired subject-bootstrap interval becomes positive at three runs overall and at four runs in the 60-subject QC stratum.
- Five-run arm calibration improves all 62 subjects by `+0.0157` on average (95% interval `+0.0049` to `+0.0269`) and reaches `0.9088` in the QC-60 sensitivity analysis (`+0.0147`, interval `+0.0040` to `+0.0259`). Independent exact decoding also rises from `0.8250` to `0.8430`, and all five repeated seeds improve.
- The branch controls identify the mechanism. Five-run leg-only calibration is neutral (`0.8747`), while calibrating both branches reaches `0.8903` with a wider interval crossing zero. A light fixed arm blend (`alpha=0.1`) reaches `0.8919`, but one-run calibration remains harmful (`0.8651`). Keep the zero-label and labeled-personalization results separate.
- Calibration is not universally safe: with five validation-selected runs, 31 subjects improve, six tie, and 25 regress. The next personalization experiment must use calibration-only quality evidence to gate or tune the arm update; it must not use held-out-run labels or post-hoc residual groups.
- The calibration-only gate follow-up is negative. Leave-one-calibration-run-out arm gain correlates only `0.03-0.06` with held-out exact-class benefit. A fixed positive-internal-gain gate applies five-run calibration to 43.7% of cases and falls to `0.8836`, significantly below universal calibration (`0.8913`).
- A leave-one-subject-out threshold gate converges to applying calibration in 99.9% of five-run cases and reaches `0.8911`, effectively reproducing the universal policy. The selector already chooses `alpha=0.1` in 82.1% of five-run cases. Close simple calibration-quality gating; at three to five runs, the best validated labeled policy is the light universal arm update.
- Full ordered-sequence extraction completed on Kaggle for all 62 subjects. Every checkpoint has shape `(48 events, 8 lags, 13,824 voxels)`, yielding 2,976 events and 1.147 GB total; labels, records, finite values, and keys all pass integrity checks.
- Sequence means reconstruct the saved hierarchy baseline exactly (`0.875164` fold-weighted). A training-subject-only arm temporal Fisher filter with temporal smoothness reaches `0.8740` balanced and `0.8238` independent accuracy, versus `0.8752`/`0.8248` mean baseline; both paired intervals cross zero and arm-pair accuracy is slightly lower.
- The learned filters are highly stable (minimum pairwise cosine `0.990`) and resemble a gently late-weighted mean, usually peaking at lag 7. Removing smoothness (`0.8736`) and using a covariance-free SVD direction (`0.8737`) are also neutral-to-negative.
- Close single global temporal weighting. The ordered sequence artifact remains valuable, but any next sequence model must learn lag-specific spatial patterns or multiple temporal components; another global HRF/filter vector is not justified.
- A low-rank temporal bank resolves part of that limitation. Two, three, and four learned Fisher components reach repeated balanced accuracy `0.87884`, `0.87878`, and `0.87864`; rank 2 is the parsimonious choice and its fold-bootstrap gain over the matched mean is `+0.00367` (`+0.00050` to `+0.00685`).
- The mechanism is complementary dynamics. Component 1 is mean-like; component 2 is a stable early-to-late contrast peaking at lag 7 in every fold. The contrast alone collapses to `0.8031`, while an explicit uniform mean plus learned contrast improves all five repeated seeds and reaches `0.87950` balanced accuracy at the 1,024 cap.
- The bounded 2,048-cap interaction reaches `0.87992` balanced and `0.83162` independent accuracy. Independent decoding improves over the original 1,024 mean hierarchy by `+0.00684` with paired interval `+0.00258` to `+0.01100`; the fixed partition moves in the same direction. This is the strongest zero-label independent model.
- Subject-averaged 2,048-cap mean-plus-contrast performance is `0.88024` balanced and `0.83185` independent across all 62 subjects, or `0.89889`/`0.84910` in the QC-60 stratum. Keep `0.8752` as the conservative primary balanced benchmark because the subject-level balanced gain interval still crosses zero; report `0.8799` as an exploratory temporal improvement.
- A confirmatory outer-safe selector now chooses among mean-cap-1024, mean-plus-contrast-cap-1024, and mean-plus-contrast-cap-2048 using four inner subject folds. It selects a temporal model in 26/30 outer folds (21 at cap 2,048) and reaches `0.88056` balanced plus `0.83142` independent accuracy.
- The selected independent gain over the original primary model is confirmed under both fold bootstrap (`+0.00326` to `+0.01039`) and subject bootstrap (`+0.00249` to `+0.01082`), with 40 subjects improving, four tying, and 18 worsening. Subject-averaged independent accuracy is `0.83165`, or `0.84889` in QC-60.
- Before repetition-consistency decoding, selected balanced improvement had a positive fold interval but a subject interval of `-0.00175` to `+0.01237`; this established the nested selector as the zero-label independent decoder but did not by itself replace the balanced headline.
- A rule-specific selector using inner independent accuracy chooses the 2,048-cap temporal candidate in 25/30 folds but lowers outer independent accuracy to `0.83068`. The balanced inner criterion is the better regularizer and remains the shared candidate-selection metric for both deployment rules.
- A nested repetition-consistency decoder now adds unlabeled within-assigned-class event similarity to the selected hierarchy score while exactly enforcing two events per class. It enumerates all 2,520 legal assignments per run and selects the similarity weight only inside four training-subject folds. Nonzero weights are selected in all 30 outer folds (`0.25` in 22, `0.5` in 8).
- The consistency decoder raises repeated balanced accuracy from `0.88056` to `0.89479` and subject-averaged accuracy to `0.89503` (`0.91417` QC-60). The paired gain is `+0.01424`, with positive fold (`+0.00930` to `+0.01910`) and subject (`+0.00766` to `+0.02036`) bootstrap intervals; all five seeds improve and 25/30 folds win.
- Use `0.8948` as the strongest zero-label result when complete balanced-run composition is known. Keep `0.8314` as the independent/unbalanced decoder because repetition-consistency assignment is transductive and design constrained. It does not replace the independent result.

## Current Metrics Snapshot

| Experiment | Metric status |
| --- | --- |
| Original 9-subject pooled split | Historical baseline: accuracy 0.8522, MCC 0.8055, ROC-AUC 0.95, PR-AUC 0.88. |
| Full-dataset pooled split | Stopped at epoch 25 by controlled policy. Final validation snapshot: accuracy 0.2629, balanced accuracy 0.2648, macro F1 0.2501, MCC 0.0206. Training accuracy reached 0.5690, so the model is fitting training data without meaningful validation generalization. |
| Full-dataset subject-wise CV + holdout | Complete. All five CV folds and final holdout are chance-level: accuracy 0.25, balanced accuracy 0.25, macro F1 0.10, MCC 0.0. |
| Corrected continuous-event modeling | The nested repetition-consistency hierarchy reaches `0.8948` repeated balanced accuracy and `0.9142` QC-60 when complete run composition is known. The inner-selected temporal hierarchy remains the strongest zero-label independent decoder at `0.8314` (`0.8489` QC-60 independent). Five-run labeled arm calibration remains a separate personalization result at `0.8913`. |

## Why This Matters

Phase 1 is designed to separate optimistic pooled-split performance from leakage-aware generalization. The paper should not claim the original 85% result as the final full-dataset result. The key publication-grade evidence will come from subject-wise cross-validation and held-out subject evaluation.

## Closeout Decision

- Broad full-cohort discovery is complete and the `ds004044_investigation_closeout_v1` protocol is frozen.
- The fresh 30-fold pass reproduced `0.8948` complete-run balanced accuracy exactly; all candidate choices and consistency weights match the frozen reference.
- The independent/unbalanced decoder remains `0.8314`; the conservative mean-window hierarchy remains `0.8752`.
- Five-run labeled arm calibration is reported separately as personalization at `0.8913` balanced and `0.8430` independent.
- All 62 subjects remain in the primary estimate. The prespecified QC-60 result is a sensitivity analysis, not a replacement cohort.
- No compatible public cohort with the exact four labels was found, so the result is explicitly a strong repeated nested estimate from one public cohort rather than universal external generalization.

## Finalization Actions

- Build thesis tables and figures from the consolidated benchmark and supporting fold, seed, class-recall, and subject-level results.
- Preserve artifact checksums and the frozen protocol with the final thesis materials.
- Describe the complete-run decoder as design-constrained transductive assignment, the independent decoder as the applicable online/incomplete rule, and calibration as labeled personalization.
- Use the affine-aware feature maps only as training-fold selection-stability evidence; do not make named-region or causal anatomical claims from representative geometry.
- Reopen modeling only if a future exact external cohort identifies a specific timing, registration, or domain-shift failure. Do not resume legacy training or begin an unrestricted architecture search.

## Q1 Confirmation Update, 2026-08-24

- The preprocessing-matched reassessment supersedes the earlier claim that the covariance hierarchy is superior to conventional MVPA. At matched `24^3 + smooth_3` preprocessing, its independent gain over linear SVM is `+0.0040` with the paired interval crossing zero.
- Kaggle kernel `kazmirfahrierniloy/thesis-nativesmooth-nested` completed. Inner subject-fold sigma selection reaches `0.8639` independent balanced accuracy and `0.8959` complete-run balanced accuracy. The selector chooses sigma `1.1` in 10 of 30 folds and `1.4` in 20.
- Recovered frozen hierarchy subject rows permit the missing paired test. Nested native smoothing improves independent subject-level accuracy by `+0.0326` with 95% bootstrap interval `[+0.0159, +0.0497]`; 41 subjects improve, one ties, and 20 regress. Its complete-run balanced gain is `+0.0152`, but that interval crosses zero.
- Kaggle kernel `kazmirfahrierniloy/thesis-grid-all-analysis` completed. Inner subject-fold grid selection chooses `48^3` in all 30 folds and reaches `0.8447` independent balanced accuracy and `0.8856` complete-run balanced accuracy without native smoothing.
- The final bounded internal experiment jointly selects from the `24^3` and `32^3` native-smoothing families plus unsmoothed `48^3`, using only inner training-subject folds. Its three unsmoothed validation anchors must reproduce `0.8098`, `0.8233`, and `0.8447` before any result is accepted.
- Publication framing is now preprocessing and evaluation protocol first. Subject-run centering is label-free but transductive, the custom hierarchy is not a demonstrated architectural improvement, and the twelve-class result supplies the broader neuroscience evidence.
- Kaggle kernel `kazmirfahrierniloy/thesis-joint-preprocessing-nested` version 2 is running the final bounded joint confirmation across nine prespecified grid and smoothing candidates.
- The frozen Kaggle analysis protocol is published as `kazmirfahrierniloy/thesis-q1-frozen-protocol`. Kernel `kazmirfahrierniloy/thesis-exact-pipeline-null` is running a two-draw smoke test that repeats inner preprocessing selection under within-run label permutation before the full 200-draw null is authorized.
- The HCP mechanism replication is frozen before outcome access in `docs/HCP_EXTERNAL_REPLICATION_PROTOCOL.md`. It uses the five genuine HCP labels, family-grouped subject validation, and no balanced assignment or post-hoc label substitution.
- A submission-structured working manuscript, journal strategy, machine-generated benchmark table, and GitHub Actions quality workflow are now tracked. A clean GitHub clone passes all 19 tests without warnings.

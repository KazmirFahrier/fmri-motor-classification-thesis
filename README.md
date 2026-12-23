# fMRI Motor Classification Thesis Work

**[Run normalization improves offline motor decoding across participants and movement sequences in task fMRI](manuscript/Q1_MANUSCRIPT.md)** explores what a decoder gains by subtracting the mean movement map of an entire unlabeled run. The discovery cohort was OpenNeuro ds004044 (62 participants).

**Main external result.** In [HCP S1200](docs/S1200_RESULTS.md), centering raised accuracy from 75.25% to 83.25% in 40 unseen participants after development in 60 others. Gains were 7 and 9 percentage points across opposite movement sequences. Both models selected zero smoothing. The comparison is conditional on these two schedules and is not a replication of forearm versus upper arm discrimination.

**External evidence.** [Midnight Scan Club results](docs/MSC_REPLICATION.md) cover 400 held out blocks from ten participants. Neither finer maps nor count correction showed a conclusive gain. This five movement task does not replicate the four class personalized models. See the [manuscript](manuscript/Q1_MANUSCRIPT.md).

## What We Are Trying To Do
- Classify four motor conditions from task-evoked fMRI volumes:
  - `Left leg movements`
  - `Right leg movements`
  - `Forearm movements`
  - `Upper arm movements`
- Use the full extracted dataset rather than only the earlier 9-subject subset.
- Preserve the completed comparison of legacy neural, continuous-event, covariance-hierarchy, temporal, and calibration approaches.
- Separate exploratory results from rigorous results:
  - pooled random-split experiments for legacy reproduction
  - subject-wise cross-validation and holdout evaluation for leakage-controlled claims
- Package the frozen result so it can be reproduced from saved sequence artifacts without retuning this cohort.

## Current Status
- [Known issues](docs/KNOWN_ISSUES.md) lists open problems. The largest: the event files of `sub-42` and `sub-52` appear to be one run out of step with their scans. Results below use the event files as released.
- The [publication manifest](manuscript/artifact_manifest.json) lists checksums for the evidence files, which are all in the repository. The personalized results table can be rebuilt from public aggregates with `python3 scripts/build_joint_table.py`.
- [Personalized validation](docs/JOINT_VALIDATION.md) reproduced 91.12% for the joint model and 90.45% for the regional veto. Both require five labeled runs from the target participant and the complete mirrored task design. These are not subject independent or external results. See the [separate table](manuscript/tables/personalized_validation.md).
- September 25 audit recovered the completed joint comparison: `0.8627` independent
  and `0.8929` design constrained fold mean balanced accuracy. The old two draw null
  matches the observed folds exactly, but its shuffling violates the mirrored task
  design verified in all 372 public event schedules. It is diagnostic only. See
  [Confirmation Audit](docs/CONFIRMATION_AUDIT_2026-09-25.md) for the correction,
  remaining evidence gaps, and the amended conditional test.
- The amended test completed all 200 permutations: six fold observed balanced
  accuracy `0.8642`, conditional null mean `0.4076`, maximum `0.4351`, and zero
  exceedances. The plus one p value is `1/201 = 0.004975`. Observed reconstruction
  and artifact consistency checks pass. This strengthens internal conditional
  evidence; the 30 fold headline estimates above remain unchanged.
- [HCP S1200 schedule transfer](docs/S1200_RESULTS.md): run centering improved five class accuracy from 75.25% to 83.25% across two schedules in 40 unseen participants. The smoothing selector chose no smoothing.
- [Event context analysis](docs/EVENT_CONTEXT.md) found a large gap between running and complete run centering, including a training representation effect.
- The repository contains the cleaned training pipeline, configs, scripts, and tests for leakage-aware experiments.
- The older notebooks and `notebook_code.py` preserve the earlier prototype workflow used to build the initial model idea.
- A result-grounded working manuscript is tracked in `manuscript/`; author identities,
  unpublished submission correspondence, and private drafts remain outside the public
  repository.
- Phase 1 full-dataset legacy runs are complete: the pooled legacy baseline was stopped at epoch 25 by the controlled decision policy, and the subject-wise legacy run completed at chance-level holdout performance.
- Broad architecture discovery is closed. Later preprocessing-matched controls show that the frozen hierarchy's advantage over a linear SVM is not statistically distinguishable from zero, so it is no longer the intended primary novelty claim.
- Earlier nested comparisons reach `0.8639` independent / `0.8959` complete-run balanced accuracy for native smoothing at `24^3`, and `0.8447` / `0.8856` for nested spatial-grid selection. The narrower smoothing pipeline improves independent subject-level accuracy over the frozen hierarchy by `+0.0326`, with 95% paired interval `[+0.0159, +0.0497]`. The completed joint comparison is reported above even though its estimate is slightly lower. None of these internal comparisons removes selection across the entire exploratory research history.
- The design-constrained repetition-consistency result remains `0.8948`, the earlier hierarchy result remains `0.8314`, and five-run labeled personalization remains separate at `0.8913` balanced / `0.8430` independent.
- Full twelve condition subject wise decoding reaches `0.6838`. Its historical
  shuffled mean `0.0832` remains descriptive until its exchangeability is audited.
- No legacy neural resume or unrestricted architecture sweep is active. Current decisions and reproducibility checks are tracked in `docs/INVESTIGATION_CLOSEOUT.md` and `experiments/confirmation/`.

## Dataset Context
- Source dataset: OpenNeuro `ds004044`
- Public dataset paper: whole-body somatotopic mapping in healthy adults
- Full extracted working set used in this thesis:
  - `62` subjects
  - `7` extraction batches
  - `4` target motor classes
- Each motor block spans `16` seconds, corresponding to `8` fMRI volumes at `TR = 2s`
- Extracted volumes are resized to a common 3D shape and saved as class-organized NIfTI files

## Why There Are Multiple Pipelines
- The early thesis result was produced on a smaller subset with a simple random split.
- The cleaned pipeline in `src/fmri_pipeline/` is designed for stricter subject-wise evaluation to reduce leakage risk.
- Both are kept here because reproducing the old result and improving it on the full dataset are both part of the thesis story.

## Project Layout
- `src/fmri_pipeline/`: core package modules.
- `scripts/`: runnable CLIs.
- `configs/`: strict YAML experiment configs.
- `tests/`: unit and smoke tests.
- `appendices/`: leakage and reproducibility notes.
- `manuscript/`: machine-generated tables and the current submission draft.
- `*.ipynb` and `notebook_code.py`: earlier thesis experimentation and Kaggle-oriented workflows.

## Research Outcome
1. The original high pooled result does not reproduce as full-dataset generalization.
2. The useful signal appears after explicit subject/run nuisance control and late event-window modeling.
3. Independent prediction, design-constrained transductive assignment, and labeled personalization are distinct protocols and are reported separately.
4. The fixed cohort, splits, seeds, candidates, QC definition, and hyperparameters are frozen against further tuning.
5. Remaining work includes resolving the original HCP design constraint, prediction artifact recovery,
   final figures and references, and independent methodological review. HCP is not an
   exact four-label replication and is prespecified separately.

## Experiment Registry
The `experiments/` directory records what is running and what has completed. Result JSONs are intentionally lightweight: they store status, protocol, metrics, fold progress, Kaggle kernel links, and artifact dataset references, not raw data or model checkpoints.

Current Phase 1 registry entries:
- `phase1_original_subset_pooled`: historical 9-subject pooled-split baseline, complete.
- `phase1_full_dataset_pooled`: full public dataset pooled-split legacy run, complete/stopped by policy.
- `phase1_subjectwise_5fold_full`: full public dataset subject-wise 5-fold plus holdout run, complete.

Current investigation registry entries:
- `continuous_temporal_basis_arm`: completed continuous-BOLD extraction and negative nested temporal-basis/arm-hierarchy screen.
- `hierarchy_subject_calibration`: completed repeated subject-fold test of labeled arm/leg/both-branch calibration in the full four-class hierarchy.
- `learned_temporal_filter_arm`: ordered eight-volume sequence extraction and training-subject-only learned temporal-filter follow-up.
- `targeted_weak_run_qc`: source-image timing, raw event geometry, and six-run motion forensics for weak runs from `sub-54`, `sub-63`, and `sub-20`.
- `repetition_consistency_assignment`: completed nested exact balanced decoder combining hierarchy evidence with unlabeled within-assigned-class repetition similarity.
- `confirmation/investigation_closeout`: completed fresh reproduction, artifact validation, consolidated benchmark, affine-aware stability maps, and external-cohort compatibility record.

These files are meant to make the repo reflect the real research process: long-running Kaggle sessions, resumable checkpoints, and metrics updated only when a run actually finishes.

## Install
```bash
pip install -r requirements.txt
```

## 1) Build Manifest Index
```bash
python scripts/build_index.py \
  --data-roots dataset/batch_01 dataset/batch_02 dataset/batch_03 dataset/batch_04 dataset/batch_05 dataset/batch_06 dataset/batch_07 \
  --class-names "Left leg movements,Right leg movements,Forearm movements,Upper arm movements" \
  --out-index artifacts/index.parquet \
  --strict
```

## 2) Run Data QC
```bash
python scripts/check_data.py \
  --index artifacts/index.parquet \
  --class-names "Left leg movements,Right leg movements,Forearm movements,Upper arm movements" \
  --manifest-qc artifacts/index_qc.json \
  --out-report artifacts/data_qc_report.json \
  --strict
```

## 3) Create Subject-Wise Splits (5-Fold + Holdout)
```bash
python scripts/make_splits.py \
  --index artifacts/index.parquet \
  --seed 42 \
  --holdout-subject-count 8 \
  --cv-folds 5 \
  --out-splits artifacts/splits_subjectwise.json
```

## 4) Train One Fold
```bash
python scripts/train.py \
  --config configs/default_4class_clip.yaml \
  --index artifacts/index.parquet \
  --splits artifacts/splits_subjectwise.json \
  --fold 0 \
  --run-name clip_baseline \
  --out-dir artifacts/runs
```

### Optional Optuna Search (per-fold)
```bash
python scripts/train.py \
  --config configs/default_4class_clip.yaml \
  --index artifacts/index.parquet \
  --splits artifacts/splits_subjectwise.json \
  --fold 0 \
  --run-name clip_optuna \
  --out-dir artifacts/runs \
  --optuna-trials 20
```

## 5) Full CV + Automatic Holdout Evaluation
```bash
python scripts/run_cv.py \
  --config configs/default_4class_clip.yaml \
  --index artifacts/index.parquet \
  --splits artifacts/splits_subjectwise.json \
  --run-name clip_cv_main \
  --out-dir artifacts/runs
```

## 6) Evaluate a Saved Checkpoint
```bash
python scripts/evaluate.py \
  --checkpoint artifacts/runs/clip_cv_main/holdout_model/best_model.pt \
  --index artifacts/index.parquet \
  --split holdout \
  --splits artifacts/splits_subjectwise.json \
  --out-dir artifacts/runs/clip_cv_main/manual_holdout_eval
```

## 7) Build Publication Bundle
```bash
python scripts/make_report.py \
  --run-dir artifacts/runs/clip_cv_main \
  --out-dir artifacts/runs/clip_cv_main/publication_bundle
```

## Metrics
- Top-1 accuracy
- Balanced accuracy
- Macro-F1
- MCC
- ROC-AUC (OvR macro)
- PR-AUC (macro)
- Per-class recall
- Bootstrap CIs for holdout (accuracy, balanced accuracy, macro-F1, MCC)

## Reproducibility
- Strict config validation before training.
- Deterministic seeding and tracked run manifests.
- Subject-wise leakage checks in split generation.
- GitHub Actions runs the unit and smoke suite from a clean checkout.
- `python scripts/build_q1_publication_tables.py` regenerates the main manuscript table
  from frozen JSON records.

## Notes
- Higher accuracy is useful, but only if it holds on the full dataset under a defendable evaluation protocol.
- `~90%` is aspirational under strict subject-wise validation; optimistic random-split results should not be treated as the final claim.
- Temporal modeling is performed pre-pooling in `TemporalResNet3D`.
- Legacy CNN+Transformer code is preserved because it is part of the thesis evolution and ablation story.

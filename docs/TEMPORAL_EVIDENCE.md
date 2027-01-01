# Does protected imaging add information beyond preserved motion?

1 January 2027 UTC. Three private Kaggle jobs running. Results pending. These exploratory checks follow the [timing recovery analysis](INCREMENTAL_MOTION.md). The aim is to test predictive information, not to establish a purely neural origin. The original protected model and these tests use the same discovery cohort.

## Four comparisons

1. **Incremental prediction.** Compare protected motion alone with protected motion plus protected imaging. The stricter primary contrast adds imaging to both original and preserved motion. Positive log loss reduction on unseen people is favorable. Report accuracy and the reverse comparison against imaging alone. Use the previous 30 outer folds, four inner participant folds, calibrated pairwise scores, linear and Gaussian motion SVMs, linear imaging SVM on the fixed 24 cubed grid at sigma 1.4. Use the 264 preserved motion measurements and 275 original measurements per event. Arm scores are four class predictions on arm events. The combined classifier explicitly uses motion, not a proposed neural decoder.
2. **Incorrect timing.** Shift the protected response design by eight frames (16 seconds) in each direction within each run with circular boundaries. Do not move the motion traces, image windows or labels. Refit regression on the native scans. Verify unshifted images and traces against saved features. Compare correct timing minus the average of both incorrect timings for the fixed grid imaging and trace probes separately. Correct timing could protect both artifacts and task responses. These controls are not permutations or an exact null.
3. **Temporal generalization.** Train at 0 to 4, 8 to 12 or 16 to 20 seconds after onset and test each window in unseen participants, keeping the training window scaler fixed. Each matrix has training windows in rows and test windows in columns. Inspect transfer between middle and late times in both directions. Primary temporal contrast: middle minus early diagonal accuracy in ordinarily adjusted imaging minus the same change in original motion. This avoids building a delayed response into the primary comparison. Also inspect masked imaging, protected imaging and preserved motion. Use 62 participants and 2976 events. Fixed linear SVM with inverse average training kernel diagonal for all temporal probes.
4. **S1200 temporal transfer.** Use the same matrices and primary contrast on the fixed 60 development and 40 evaluation participants in both LR to RL and RL to LR directions. Sample the nearest volumes to the same three time points per window, mask on the supplied brain grid, sample every third voxel and center maps across the ten blocks in each run. Regress 24 motion terms for ordinary adjustment; for protection first remove the span of ten response regressors from those terms. Compare both imaging branches with masked imaging, original motion and preserved motion. Report both directions, averaging within participant for intervals. Five classes, different timing, preprocessing and motion sources. Fixed order and acquisition direction are confounded. This is a conditional timing comparison, not replication of forearm versus upper arm decoding or transfer of trained weights across cohorts.

## Interpretation

Use 20000 paired participant bootstrap draws, averaging repeats or directions before resampling. Report all directions and windows; no picking the best. Evidence for the timing pattern requires a positive primary imaging versus motion contrast in both cohorts, with direction specific results and intervals disclosed. Check whether a similar timing benefit appears in motion traces. An accurate motion control, or a timing benefit that also appears in traces, limits interpretation. No accuracy gain can rule out unmeasured artifacts, schedule effects or visual cues.

## Private runs

* [Evidence v1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-motion-evidence): [fusion and temporal matrices](../scripts/motion_evidence.py), 30 fusion folds and five temporal matrices. SHA256 dbd083b037eccbed882ebb36c532a0707bfa2f6819f98a3214650e056930e2a2.
* [Incorrect timing v1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-motion-mistiming): [timing controls](../scripts/motion_mistiming.py), verify 372 scans and 62 checkpoints. SHA256 a0b4d2ed7a29b08d2045c39e6ae0b9026c5ee199867c0cb658de4fefc65db361.
* [HCP pilot](https://www.kaggle.com/code/kazmirfahrier/thesis-s1200-motor-pilot): version 15 stopped at the secret access gate before data retrieval. Version 16 submitted from the private editor with the same [HCP analysis](../scripts/hcp_windows.py) and [common temporal code](../scripts/time_transfer.py). Verify all 100 participants, both directions and five matrices before interpretation. Combined analysis body SHA256 f093f4a9db72d64f52787a380d687d0181faae0c4fd4781975702a28f3a1d2f7.

Use [discovery staging](../scripts/stage_signal_tests.py) with the prior verified brain reference and private checkpoint sources. Use [HCP staging](../scripts/stage_hcp_windows.py) with authorized private transfer roster notebook and private pilot metadata. Keep staged notebooks, credentials, logs, imaging and participant outputs outside Git.

```sh
python3 scripts/stage_signal_tests.py evidence /private/evidence /private/res-02_desc-brain_T1w.nii.gz
python3 scripts/stage_signal_tests.py mistiming /private/mistiming /private/res-02_desc-brain_T1w.nii.gz
python3 scripts/stage_hcp_windows.py /private/v7.ipynb /private/kernel-metadata.json /private/hcpwindows
```

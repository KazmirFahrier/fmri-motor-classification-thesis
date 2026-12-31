# Motion sensitivity and accuracy recovery

31 December 2026 UTC. Both private Kaggle jobs completed. Exploratory follow up to the [masked benchmarks](CLEAN_MOTOR.md). [Timing and anatomy results](../findings_2026-08-18_interpretation/experiments/motion_timing.results.json) and [matching and projection results](../findings_2026-08-18_interpretation/experiments/motion_projection.results.json).

## Results

**No accuracy recovery.** Retain the original masked and adjusted sensitivity estimates separately. Do not promote the projected model. Four class accuracy (%) below. Shifted and real regression are alternative adjustments to the same masked input. The last column adds projection to real regression.

| Decoder | Masked | Shifted | Real | Real plus projection |
| :--- | ---: | ---: | ---: | ---: |
| Independent | 88.62 | 83.76 | 81.34 | 73.47 |
| Balanced assignment | 92.18 | 88.16 | 86.08 | 76.12 |
| D5 | 91.22 | 86.29 | 83.00 | 76.27 |
| Specialist | 93.33 | 88.06 | 84.74 | 77.84 |

**Timing.** Even the shifted control reduced independent accuracy by 4.87 points (paired 95% interval 3.55 to 6.19). Real regression reduced it by an additional 2.42 points (0.44 to 4.44). For the specialist the respective losses were 5.28 (3.85 to 6.71) and 3.31 (1.45 to 5.22). The additional loss for balanced assignment was 2.08 (−0.05 to 4.32), and for D5 3.29 (1.51 to 5.13). Some loss is sensitive to timing, but aligned regressors can remove both task responses and artifacts. One shift per run cannot quantify the proportion due to either.

**Anatomy.** Motor cortex alone scored 68.45% before and 63.15% (60.50 to 65.75) after regression. Adding postcentral cortex gave 77.33% before and 73.37% (71.01 to 75.65) after. These four class scores exceed nominal 25% chance. They show that regional images retain predictive information, not that its origin is exclusively neural.

**Matching.** Across 372 pairs the mean standardized distance fell from 5.13 to 3.84, but the largest absolute standardized difference remained 0.75. Motion alone classified forearm versus upper arm at 79.77% on all arm events and 77.88% (74.06 to 81.61) on matched events. Binary imaging accuracy on the matched subset was 83.68% masked and 77.61% adjusted. These are separate classifiers, not a test of equivalence or of incremental image information. Matching did not remove the confound.

**Projection.** Relative to real regression alone, projection reduced independent accuracy by 7.86 points (6.38 to 9.42) and specialist accuracy by 6.90 (5.31 to 8.57). The shuffled projection gave 81.18% and 84.61% respectively. Mean held out motion R squared was negative before and after projection (masked −0.008 to −0.064; adjusted −0.094 to −0.072). The ridge probe did not beat its mean reference on average, so it cannot demonstrate motion invariance. Predicting labels from motion is a different task.

**Verification.** The timing log recorded 372 scans, 62 participant checks and 90 benchmark fits. The projection log recorded 180 benchmark fits. All five seed scores were checked against the previous masked and adjusted results across the four models and five reporting groups. The aggregate files exclude individual records.

**Next test.** Compare motion alone against motion plus imaging using the same held out participants and training only fusion. Measure paired changes in log loss and accuracy. Incremental prediction would show information beyond the measured motion model, not establish causality.

## Timing and anatomy

[Timing job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-motion-timing) version 1, [analysis](../scripts/motion_timing.py).

1. **Temporal placebo.** Rebuild each raw motion trace and denoised scan on Kaggle. Require agreement with the previous event motion windows and adjusted 24 cubed maps at sigma 1.4. Circularly shift the 24 motion columns together by one seeded offset per run, 40 through 192 frames out of 232. Verify identical design rank. Compare real minus shifted regression and shifted minus masked accuracy. A larger loss with real timing indicates temporal specificity, not proof of contamination. The shift preserves circular structure, can overlap task cycles and is not a permutation null.
2. **Anatomical restriction.** Intersect the strict interior mask with Harvard Oxford precentral and supplementary motor parcels (7 and 26); separately add postcentral cortex (17). Mask before normalized smoothing and standardization. Test the same 24 cubed independent probe at sigma 1.4 before and after real motion regression. This tests regional sufficiency, not necessity. Coarse affine localization, task cues and correlated motion remain limitations.

## Matching and projection

[Projection job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-motion-projection) version 1, [analysis](../scripts/motion_projection.py).

3. **Motion matching.** Among four possible forearm versus upper arm pairs per run, retain the closest by Euclidean distance on 13 participant standardized measures: mean six pose terms, RMS six derivatives and mean frame displacement over 11 samples from onset. This yields 372 pairs, 744 events, half the arm events. Use labels only for selecting the scoring subset, not to refit or tune on test observations. Compare the same predictions on all arms and on matched events. Report balance and a binary motion only classifier using all 275 measurements. Residual predictability or weak balance limits the inference. Matching does not guarantee equal motion or remove information from the other events in an offline run.
4. **Motion projection.** On both masked and already adjusted features, estimate 12 principal directions of standardized motion from training participants only. Remove the orthogonal span of the corresponding brain feature cross covariances before fitting. Compare with no projection and the same rank projection after shuffling motion rows within training runs. Test binary arm classification, all four original decoders and held out motion prediction. Motion R squared uses a training ridge model with mean Gram diagonal penalty and error relative to the training mean, pooled over the 275 standardized outputs within each participant and seed. Negative values are possible. Orthogonality on training data does not imply invariance on new participants.

## Decision and verification

Prioritize the independent decoder and report the personalized specialist separately. Compare accuracy and motion predictability jointly. A promising recovery would improve adjusted accuracy without increasing held out motion predictability and outperform the shuffled control. A gain on masked data alone is not recovery from motion regression. Do not select a new benchmark from these exploratory comparisons. Known count assignment and five labeled calibration runs remain separate information budgets.

Keep the corrected scan timing, 62 subjects, 372 runs, 2976 events, five seeds, six subject folds and archived grid choices. Reproduce all original masked and adjusted seed scores before interpreting either job. Report paired changes using 20000 participant bootstrap draws after averaging repeats. Intervals are descriptive, not adjusted across analyses. Binary arm accuracy differs from four class recall on arm events.

Check timing.json after 62 verified participants and 90 benchmark fits; check projection.json after 180 fits. Only publish aggregates. Use the [builder](../scripts/stage_motion_tests.py) with the archived brain reference and atlas from [regional scaling](REGION_SCALE.md):

```sh
python3 scripts/stage_motion_tests.py timing /private/timing /private/references
python3 scripts/stage_motion_tests.py projection /private/projection /private/references
kaggle kernels push -p /private/timing
kaggle kernels push -p /private/projection
```

Staged script SHA256: timing `fc917a86e38b68a8cde2fcfada04cbc9a12ec131d90ba245d312c05a54e9545f`, projection `c6e5954a4b90778ab03cf3917b9e44cd5b7e37cbe56da1ea4a4a85865dbb9b96`.

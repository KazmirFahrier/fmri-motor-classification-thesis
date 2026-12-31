# Motion sensitivity and accuracy recovery

31 December 2026 UTC. Two private Kaggle jobs submitted. Results pending. This is an exploratory follow up to the [masked benchmarks](CLEAN_MOTOR.md). The aim is to separate sensitivity to the timing of estimated motion from generic losses due to regression, and test less aggressive ways to reduce motion predictability. No single test identifies a neural source.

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

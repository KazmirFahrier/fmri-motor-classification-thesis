# Does imaging improve predictions beyond measured motion?

31 December 2026 UTC. Both private Kaggle jobs started. No results yet. Exploratory follow up to [motion sensitivity](MOTION_TESTS.md) using corrected ds004044 event timing. All analyses keep 62 participants, 372 runs, 2976 events, five seeds and six outer subject folds. No held out label is used to construct timing regressors, fit fusion or select low motion cases. D5 and the specialist separately require the other five labeled runs of the test person for calibration.

## Incremental prediction and low motion

[Private job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-motion-incremental), [analysis](../scripts/motion_incremental.py).

1. **Incremental information.** Primary endpoint: motion only log loss minus combined motion and adjusted imaging log loss on unseen people, in natural log units. Positive is better. Also report accuracy gain, masked imaging comparisons and whether adding motion improves over imaging alone. Fit linear and Gaussian kernel motion classifiers on 275 event features and separate linear imaging classifiers on fixed 24 cubed maps at sigma 1.4. Train logistic combinations on pairwise decision scores from four inner subject folds. Refit the base classifiers on the outer training set for test predictions. Standardize within each fit. The same outer test events and calibration scheme apply to all models. An improvement establishes predictive value beyond these motion predictors, not beyond all possible artifacts.
2. **Low motion evaluation.** Report the same predictions on the two runs per person with lowest mean frame displacement (992 events), and all runs of the 21 people with lowest mean displacement (1008 events). Check mean displacement against the prior archive. These are relative ranks, not a motion free threshold. Report displacement ranges and paired changes in the original four decoders. This restricts scoring, not training or the calibration runs. Arm results in fusion are four class scores restricted to arm events.

## Timing and regression

[Private job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-motion-protected), [analysis](../scripts/motion_protected.py).

3. **Protect event timing.** Use a separate smooth response per selected onset with no class identities. Convolve an eight sample box with a fixed pulse proportional to lag to the fifth power times exp(negative lag), truncated at 16 samples after convolution. Project the 24 motion columns off the centered response span before regression. Check rank and orthogonality. Rebuild all four frozen decoders and compare against both masked and ordinarily adjusted branches. Assess independent accuracy first. Report paired differences rather than claiming equivalence from an interval spanning zero. Apply the same regression to the motion design itself and classify the surviving motion traces. Protecting event responses can also protect artifacts synchronized to the task. This negative control is not a matched feature count comparison to the original motion decoder.
4. **Temporal separation.** Compare equal windows at samples 0 through 2, 4 through 6 and 8 through 10 (0 to 4, 8 to 12 and 16 to 20 seconds from onset). Use separate motion, masked, adjusted and protected classifiers. Compare each later window to its own first window. Images use the same 24 cubed grid and sigma 1.4. These are offline diagnostics, not causal tests or online decoding. Late motion and responses to nearby events may persist.

## Reporting and replay

Use paired participant bootstrap summaries (20000 draws) after averaging seeds. Require replay of the masked and ordinarily adjusted reference seed scores, all 30 fusion folds and 60 reference folds in incremental.json. For protected.json check 372 scan verifications, 62 checkpoints and 90 decoder folds. Inspect only aggregate outputs for publication. See the [builder](../scripts/stage_incremental.py) and [prior data requirements](CLEAN_MOTOR.md). The protected job uses the public scans directly on Kaggle. Both require private clean motor outputs.

```sh
python3 scripts/stage_incremental.py incremental /private/incremental /private/res-02_desc-brain_T1w.nii.gz
python3 scripts/stage_incremental.py protected /private/protected /private/res-02_desc-brain_T1w.nii.gz
kaggle kernels push -p /private/incremental
kaggle kernels push -p /private/protected
```

Version 1 script SHA256: incremental `8028fd801a7d5e16e3f1b514942a109e68bd2444d7127122ef42d68f842b95f0`, protected `11327d757a7042ebef9194261450d65a4a3abcf6fa98ebf1920f8d2cb10311cf`.

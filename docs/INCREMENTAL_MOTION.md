# Does imaging improve predictions beyond measured motion?

1 January 2027 UTC. All four tests completed. Exploratory follow up to [motion sensitivity](MOTION_TESTS.md) using corrected ds004044 event timing. All analyses keep 62 participants, 372 runs, 2976 events, five seeds and six outer subject folds. No held out label is used to construct timing regressors, fit fusion or select low motion cases. D5 and the specialist separately require the other five labeled runs of the test person for calibration.

## Results

**Timing protection recovered most of the accuracy lost to ordinary regression, but preserved class information in motion traces too.** Four class accuracy below. Masked means no additional motion regression. Changes are paired percentage points from unrounded scores, with descriptive 95% participant bootstrap intervals.

| Decoder | Masked % | Ordinary % | Protected % | Protected minus ordinary | Protected minus masked |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Independent | 88.62 | 81.34 | 87.44 | +6.10 (4.06 to 8.17) | −1.18 (−1.83 to −0.53) |
| Known class counts | 92.18 | 86.08 | 90.46 | +4.38 (2.38 to 6.38) | −1.72 (−2.57 to −0.90) |
| D5 | 91.22 | 83.00 | 90.06 | +7.06 (5.42 to 8.81) | −1.16 (−1.81 to −0.50) |
| Personalized specialist | 93.33 | 84.74 | 91.90 | +7.15 (5.44 to 8.94) | −1.44 (−2.12 to −0.77) |

On arm events the independent and specialist four class scores reached 81.91% and 89.69%. These are not binary arm scores. The specialist also uses the mirrored schedule and class counts. The motion design after the same protection and regression scored **53.57%** (50.56 to 56.54) alone. This exceeds nominal 25% chance but does not quantify how much the image decoder relies on artifacts.

**Temporal separation.** Separate fixed grid probes, four class accuracy by seconds from event onset:

| Input | 0 to 4 s | 8 to 12 s | 16 to 20 s | Middle minus early, points |
| :--- | ---: | ---: | ---: | ---: |
| Masked imaging | 52.71 | 86.87 | 83.31 | +34.16 (31.32 to 37.04) |
| Ordinary regression | 40.25 | 77.43 | 69.79 | +37.18 (34.65 to 39.76) |
| Protected regression | 39.06 | 85.54 | 82.77 | +46.48 (44.11 to 48.82) |
| Motion only | 53.04 | 51.90 | 53.86 | −1.14 (−3.47 to 1.21) |

The delayed imaging advantage also occurs without protecting a delayed response. This supports temporal separation from the measured motion profile, not proof of a neural source. The protected design itself favors delayed responses. The motion window probes use original traces, distinct from the protected motion control above. Report ordinary and protected results together.

[Timing aggregates](../findings_2026-08-18_interpretation/experiments/motion_protected.results.json). Version 2 logs confirmed 372 scans, 62 participant checks and 90 benchmark fits. All reported seed contrasts matched the component scores and prior reference results. Output SHA256: `c97c3e32d79c95d4453c71695c4294aa888d7c31ce90eaa01382c2da852c5201`.

### Incremental prediction

Adding adjusted imaging to the motion classifiers reduced four class log loss from 0.8851 to 0.3389, a paired reduction of 0.5462 (95% participant bootstrap interval 0.4827 to 0.6126). Accuracy improved by 25.72 percentage points (23.23 to 28.25). Both gains were positive in all five repeats. Imaging adds predictive information beyond these motion predictors, but could still encode unmeasured artifacts.

| Evaluation | Mean displacement (mm) | Motion % | Adjusted imaging % | Combined % | Gain over motion, points (95% interval) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| All 2976 events | 0.193 | 62.37 | 82.27 | 88.08 | 25.72 (23.23 to 28.25) |
| Two quietest runs per person | 0.173 | 62.46 | 82.32 | 89.50 | 27.04 (23.37 to 30.63) |
| Quietest 21 participants | 0.135 | 58.61 | 84.31 | 89.31 | 30.69 (27.20 to 34.40) |

On arm events alone, four class accuracy rose from 73.43% using motion to 85.58% combined, a gain of 12.15 points (9.29 to 15.28). This does not measure binary discrimination between the two arm classes.

The combined model explicitly uses motion. It gained 5.81 points (4.24 to 7.39) over adjusted imaging alone. Masked imaging without extra regression scored 87.72% alone and 89.68% with motion. These are calibrated fixed grid comparisons, not the archived independent SVM or personalized specialist. Neither low motion selection nor combined accuracy establishes recovery without motion artifacts.

[Aggregate results](../findings_2026-08-18_interpretation/experiments/motion_incremental.results.json). Verified 30 fusion folds, 60 reference folds, original benchmark seed scores and paired contrasts. Protected version 1 failed before scoring because the 24 grid probe shared its sampling cache with a 32 grid request. Version 2 separates the caches without changing the design. A synthetic test reproduced the error and passed both grids after the fix. Version 2 script SHA256: `623b997b9f4239bdf07fffb9461ae5367858740f903ef80a98765d1e2775ecfd`.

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

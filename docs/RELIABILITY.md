# Repetition reliability and correlated errors

Protocol recorded during [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-reliability)
before viewing outcomes. This follows the [loss audit](SPECIALIST_AUDIT.md)
on the same 62 people and is exploratory, not independent confirmation.

## Decision

Freeze the mirror and count specialist. Estimate the probability that D5
is correct on the matching repetition. Primary rule: if the combined
estimate is below 0.5, veto the proposed change and keep original D5.
Otherwise use the specialist. This never changes any additional event.
Success requires zero correct D5 decisions lost and accuracy above 90%
on all decisions. Separately report the cost in blocked fixes. A stricter
0.8 cutoff and two simpler models are descriptive comparisons only.

## Evidence and fitting

* Margin: the existing minimum signed D5 margin.
* Imaging: spatial cosine similarity between early and late mean maps,
  cosine similarity between odd and even mean maps, root mean square
  amplitude of the mean map and personal ridge support for the predicted
  class over its strongest rival. Maps use the original eight detrended
  time samples. These measures are not direct physiological measurements.
* Combined: imaging plus both D5 margins, whether D5 predictions agree,
  and ridge support from the other occurrence for the candidate class.
  Agreement is always absent on actual changes, so evaluate these separately.

For each seed and outer fold, use correctness on all 48 events of each
other validation participant to fit standardized logistic regression
(C=1, no class weighting). Predict the excluded participant only. Neither
the base population model nor this reliability model fits on that person.
D5 and ridge still require five labeled personal runs outside the test
run. Only run six uses exclusively earlier runs. This is offline prediction
with a known mirrored schedule, not independent event classification.

Measure binary error correlation and conditional error rates for chronological
pairs and for the least confident event versus its mirror. Report ranking
(AUC, larger is better) and probability error (Brier score, smaller is better)
on 1,860 routed decisions and 273 proposed changes. The latter contain
only five wrong mirrors, including two cases where D5 was also wrong.
Do not treat these repeated observations as independent. Report paired
accuracy differences using 20,000 participant bootstrap draws holding all
runs and seeds together. The analysis does not refit inside bootstrap draws.

## Results

Version 1 completed all 30 folds and passed the replay checks.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/reliability.results.json).
No rule met strict preservation. All retained full coverage.

| Veto model | Cutoff | Overall accuracy | D5 errors fixed | Correct D5 lost | Losses prevented | Fixes blocked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen specialist | none | 90.70% | 268 | 3 | 0 | 0 |
| Combined primary | 0.5 | 90.42% | 225 | 1 | 2 | 43 |
| Imaging | 0.5 | 90.69% | 266 | 2 | 1 | 2 |
| Margin | 0.5 | 90.70% | 268 | 3 | 0 | 0 |
| Combined | 0.8 | 89.76% | 127 | 1 | 2 | 141 |
| Imaging | 0.8 | 90.48% | 234 | 2 | 1 | 34 |
| Margin | 0.8 | 90.41% | 224 | 2 | 1 | 44 |

The primary veto lost 41 net correct decisions versus the frozen specialist
(paired 95% interval for accuracy change: negative 0.38 to negative 0.17
percentage points). Imaging alone lost one net decision. These are 14,880
predictions on 2,976 events, not independent observations.

Across 7,440 chronological pairs including repeated seeds, the second
prediction was wrong 34.20% of the time when the first was wrong and
7.81% when the first was correct (phi 0.270). For routed arm events,
the matching error rates were 19.37% and 7.97% (phi 0.161). This is
association, not a diagnosis of movement execution or physiology.

| Estimator | Routed AUC | Routed Brier | Proposed change AUC | Proposed change Brier |
| :--- | ---: | ---: | ---: | ---: |
| Margin | 0.735 | 0.094 | 0.663 | 0.032 |
| Imaging | 0.721 | 0.096 | 0.757 | 0.029 |
| Combined | 0.827 | 0.084 | 0.699 | 0.118 |

The combined estimator ranked repetitions best on all routed events,
but predicted only 73.85% mean correctness where the specialist actually
proposed changes. Observed correctness there was 98.17% (268 of 273).
The model learned across all events, not specifically the rare subset
where predictions disagree and the quota check passes. Five wrong mirrors
are too few to infer a stable ranking or tune a new threshold. Keep the
frozen specialist. Evaluate calibration on proposed changes in new data
before adopting a veto.

## Reproduction

Requires authorized access to private Kaggle inputs.

```sh
python3 scripts/build_reliability.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/reliability
kaggle kernels status kazmirfahrierniloy/thesis-arm-reliability
kaggle kernels output kazmirfahrierniloy/thesis-arm-reliability -p results/reliability
```

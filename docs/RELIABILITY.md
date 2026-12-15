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

## Reproduction

Requires authorized access to private Kaggle inputs.

```sh
python3 scripts/build_reliability.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/reliability
kaggle kernels status kazmirfahrierniloy/thesis-arm-reliability
kaggle kernels output kazmirfahrierniloy/thesis-arm-reliability -p results/reliability
```

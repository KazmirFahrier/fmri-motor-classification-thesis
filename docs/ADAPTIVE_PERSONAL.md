# Adaptive personalization

[Private Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-adaptive-personal).
Exploratory follow up to [personal boundaries](PERSONAL_BOUNDARY.md).
Primary comparison is the adaptive blend versus D on combined arm accuracy
with two calibration runs. Inspect class recalls separately. Other contrasts
are exploratory without adjustment for multiple testing.

## Results

[Kaggle statistics](../findings_2026-08-18_interpretation/experiments/adaptive_personal.results.json).
Version 1 completed all 30 folds and replay checks across 62 people.

| Labeled runs | Fixed D arm accuracy | Selection | Blend |
| --- | ---: | ---: | ---: |
| 1 | 84.64% | 84.08% | 84.42% |
| 2 | 85.67% | 84.86% | 85.49% |
| 5 | 87.70% | 86.90% | 87.35% |

With two runs, the blend difference from D was negative 0.18 percentage
points (95% interval negative 0.46 to positive 0.11). Arm accuracy rose
for 28 people and fell for 31. Upper arm recall was 82.86% versus 83.14%,
and forearm recall 88.13% versus 88.20%. Selecting one method lost 0.80
points (interval negative 1.19 to negative 0.43). Using only the first
two runs to predict runs 3 through 6 gave 86.92% for fixed D, 86.31%
for selection and 86.65% for blending. Keep the fixed personalization
rule for combined arm accuracy. This does not rule out other adaptive rules.

## Design

The fixed source arm gate never changes. Candidates are D (alignment with
both corrections), alignment alone, C (both corrections), B (weight update),
A (bias correction) and the unmodified binary SVM vote. No target run
contributes to fitting or selection. Score calibration arm events by
squared error of signed margin against positive one for forearm and
negative one for upper arm. This surrogate can favor certain margin scales.

For two or five labeled runs, hold out each calibration run in turn for
inner validation. For one run, split the temporally ordered eight events
into two halves with one of each movement. These halves share run level
preprocessing and are not independent. The one run selector is exploratory.
Outer evaluation always uses separate runs. The previous fixed D shrinkage
formula uses half a run during single repetition fitting.

Select uses minimum mean inner loss with ties resolved in candidate order.
Blend averages margins with weights proportional to exp of negative half
summed squared error times prior weight. Prior mass is half on D, one tenth
on each other candidate. Refit candidates with all calibration observations.
No extra scans. Average correctness over all eligible calibration choices,
not multiple predictions pooled into one vote. Examine chronological first
runs separately. Bootstrap participants 20,000 times after averaging seeds
and choices, conditional on fitted models. Selection counts are repeated
participant, seed and subset decisions rather than unique people.

## Replay

Package with `python3 scripts/build_adaptive_personal.py`. Push the generated
adaptive_personal folder on Kaggle. Require adaptive.json stage complete,
30 folds, exact frozen and binary vote predictions, and prior correct counts
and chronological predictions for all five fixed personalized methods.
All analysis runs on Kaggle.

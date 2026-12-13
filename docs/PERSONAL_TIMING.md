# Personal timing audit

[Private Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-personal-timing).
Exploratory follow up to [personal boundaries](PERSONAL_BOUNDARY.md).
Primary endpoint is the difference in combined arm accuracy for personal
timing versus fixed D using two labeled runs. Other comparisons are secondary.

## Results

Version 1 reproduced the baseline across 30 folds and 62 participants.
[Kaggle statistics](../findings_2026-08-18_interpretation/experiments/personal_timing.results.json).

| Labeled runs | Fixed D arms | Shared timing arms | Personal timing arms | Personal four class |
| --- | ---: | ---: | ---: | ---: |
| 1 | 84.64% | 84.73% | 84.74% | 87.44% |
| 2 | 85.67% | 85.72% | 85.93% | 88.03% |
| 5 | 87.70% | 87.63% | 87.92% | 89.03% |

Two run gain versus D was 0.26 percentage points (95% interval 0.02 to
0.51). Versus shared timing it was 0.21 (negative 0.01 to positive 0.45).
Chronological first two versus D gained 0.04 (negative 0.44 to positive
0.48). The five run gain over D was 0.22 (negative 0.19 to positive 0.65).
Keep D as reference. The evidence for personal timing is modest.

Mean signed source margin was largest at 12 seconds overall and in later
runs, but at the first available sample (6 seconds) in run 1. This is
descriptive. Peak lag matched between odd and even runs in 16.13% of
people. Residual profile correlation averaged 0.242 (0.138 to 0.345).
Mean margins for the selected persistent errors were negative throughout.
No immediate arm to arm transitions existed. The remaining mixed context
category cannot distinguish rest from individual untracked tasks.

## Design

Use the eight stored time points at offsets 3 through 10 TR (6 through
20 seconds). The model scores movement discrimination, not BOLD onset,
physiological peak or duration. The first six seconds are unavailable.
The last samples extend beyond the 16 second movement block. Offline
centering and detrending use each run without class labels.

Keep the frozen gate, spatial alignment, weight correction and calibrated
intercept of D. Estimate each lag's mean signed source arm margin from
calibration arm events. Clip negative means to zero, normalize to unit
sum and mix with uniform weights as k/(k+2) personal plus 2/(k+2)
uniform. Fall back to uniform if all means are nonpositive. Use the same
rule with training participant profiles as a shared timing control. Only
the test event time weights change. No target labels enter adaptation.

Average correctness over all eligible calibration choices separately for
one, two and five labeled runs, using 30 frozen subject splits. Check
chronological first runs separately. Use 20,000 participant bootstrap
draws, seed 20261212. Intervals condition on fitted models.

Compare odd and even run profiles via mean within person Pearson correlation
before and after subtracting each half's group mean at every lag. Peak
agreement counts identical maximizing lags. Persistent event profiles are
selected by wrong predictions and inherently biased toward negative scores.
Context uses a tracked event onset exactly eight TRs earlier. Untracked
includes rest and other classes. These counts cannot establish interference.

## Replay

Package via `python3 scripts/build_personal_timing.py`. Push personal_timing
from the interpretation Kaggle folder. All numerical work runs on Kaggle.
Require timing.json stage complete, 30 folds, exact fixed D counts and
chronological predictions and the original 139 persistent events.

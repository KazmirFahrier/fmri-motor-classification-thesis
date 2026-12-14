# Task design, variability and conditional accuracy limits

2026-12-13. Exploratory analyses on the same cohort. No tuning or changes
to the frozen model. [Task kernel](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-task-variability)
and [measurement model](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-margin-noise).

## Practical limits

Both Kaggle jobs completed as version 1. [Task results](../findings_2026-08-18_interpretation/experiments/task_variability.results.json).
62 participants, 372 runs, 2976 four class events and 30 frozen subject
folds. Pooled accuracies below are not complete run assignments.

| Rule | True arm events | All four classes |
| --- | ---: | ---: |
| Frozen predictions | 82.49% | 86.31% |
| Threshold from five other runs | 82.39% | 86.26% |
| Earlier personalized D5 | 87.70% | 88.92% |
| Best threshold with test labels | 88.17% | 89.15% |
| Perfect correction of arm swaps with test labels | 98.19% | 94.16% |

[D5](PERSONAL_BOUNDARY.md) is a prior exploratory result with labeled
calibration and changed features, not a rerun or a threshold only method.
Its 88.92% is a demonstrated result, not a limit or a prospective guarantee.
The last two rows use the answers and must not be reported as validation.
The first oracle maximizes the number correct over a single scalar cut
per participant and fit, keeping the arm gate and score direction fixed.
The second corrects every forearm versus upper arm swap but leaves every
other error fixed. Neither bounds a new model. The held out threshold
uses only correctly gated arm examples from the other five runs, rotating
the test run. Its arm gain was negative 0.09 points [−1.20, 1.12].

## Timing and carryover

Reconstruct 224 volumes per scan from the twelve condition 24 cubed archive.
Opening rest is unavailable. Verify all overlaps and schedules. Estimate
16 lags per movement with scan centering and ridge penalty one. Average the
two arm curves in registered precentral, postcentral and supplementary motor
voxels. The peak of the standardized response between 2 and 22 seconds
had median 8 seconds, quartiles 6.5 and 10. One peak was at a boundary.
Odd versus even runs differed by 3.32 seconds on average in absolute terms,
with correlation 0.264 [−0.065, 0.572]. Run 1 minus later averaged
0.35 seconds [−1.32, 2.03]. A single run is noisier than five pooled runs.
This measures block responses, not a physiological impulse response.

Subtract only the modeled preceding block tail in samples 3 through 7
from the [personal projection](ARM_RESPONSE.md), leaving later samples
unchanged. The current label sign in the archived context was undone
before comparing scores. This is a schedule informed diagnostic, not an
independent decoder. Accuracy at 6 through 20 seconds fell from 72.31%
to 65.66%, change −6.65 points [−8.54, −4.91]. Among 139 persistent
swaps it helped one and hurt eleven relative to this projection. The
shorter 6 through 14 second comparison fell by 9.41 points. Correlated
movement schedules and imperfect additive modeling can remove useful
signal; this does not prove the absence of interference.

## Spatial overlap

Average repetitions at 6 through 20 seconds, subtract the run mean of
the four target movement types, then correlate across distinct runs of
the same participant in the same motor mask. Same movement correlation
was 0.475 versus 0.353 for different arm movements. Difference 0.122
[0.091, 0.157]. Forearm minus upper arm contrast correlation was 0.161
[0.129, 0.195]. Shared structure coexists with repeatable distinctions.
Spatial similarity is not a percentage of shared neurons or an error floor.

## Score variability

[Score results](../findings_2026-08-18_interpretation/experiments/margin_noise.results.json).
For each person and frozen fit, use only true arm events and the scalar
forearm minus upper arm decision score, forcing a binary prediction.
Estimate the midpoint and orientation on five labeled runs, then test the
sixth, rotating over runs. This differs from the original four class gate.

Under equal priors and equal variance Gaussian scores, predicted accuracy
is the standard normal CDF at half the absolute class mean difference
divided by the pooled standard deviation. The plug in estimate was 84.50%
versus 84.52% observed [81.61%, 87.14%]. The paired prediction error was
negative 0.01 percentage points [negative 0.69, positive 0.71].
This is aggregate agreement, not validation of normality or an upper
bound across representations. The score is not a direct neural measure.

Using only the RMS difference between same movement repetitions divided
by the square root of two estimated 85.59%, optimistic by 1.07 points
[0.13, 2.05]. That method assumes independent errors with equal variance
and misses shared run effects. Removing run 1 from both calibration and
testing gave 85.73% predicted versus 85.69% observed with pooled variance.
This changes the training size and does not establish why run 1 differs.

## Replay

Run in private Kaggle projects with access to the metadata sources:

```sh
base=findings_2026-08-18_interpretation/kaggle
kaggle kernels push -p "$base/task_variability"
kaggle kernels push -p "$base/margin_noise"
```

Both use 20000 participant bootstrap draws, seed 20261213, averaging
repeated fits within participants. Intervals are pointwise, conditional
on the fitted models, and do not correct for exploratory comparisons.

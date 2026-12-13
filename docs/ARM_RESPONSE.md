# Arm response and neighboring movements

Exploratory follow up to [matched repetitions](MATCHED_ARM_PAIRS.md).
The outcome is evidence for the correct arm movement, not accuracy.
Do not use these labeled diagnostics as predictions for a new participant.

## Reproduction

Version 2 completed on Kaggle. [Aggregate results](../findings_2026-08-18_interpretation/experiments/arm_response.aggregate.json).

Use the private [Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-response).
Stage [the script](../scripts/arm_response_kaggle.py) with the
[metadata](../findings_2026-08-18_interpretation/kaggle/arm_response/kernel-metadata.json)
and submit with `kaggle kernels push -p <directory>`.
Inputs are the three twelve movement offset zero shards and the frozen
independent predictions. No fitting on the local computer is required.

Each scan contributes TRs 8 through 231. Overlapping samples must agree
exactly. The opening rest block is absent. These are standardized spatial
patterns on a 24 cubed grid, not raw amplitudes or physiological response
estimates. The projected timelines in projections.npy follow the subject
order in summary.json, then run order. responses.csv contains arm events.

For each participant and test run, form a unit forearm minus upper arm
contrast using seconds 6 through 14 of the other five runs. Center scans
over time and divide projections by the training projection standard
deviation. Reverse the sign for upper arm events so positive is favorable.
The test scan mean uses all volumes without labels. This is offline analysis.

Regress training projections on separate lags 0 through 15 for each of
12 movements with run centering, rest reference and ridge penalty 1.
Context is the preceding movement at lags 8 through 15 followed by the
next movement at lags 0 through 7. Residual subtracts only that context
from measured evidence. This assumes additive responses and cannot
exclude nonlinear interference or longer effects. The expected curve is
a training reference, not a prediction of the test label.

Arrays in run and paired are participant means for each side, difference,
and 95 percent pointwise percentile limits from 10000 participant resamples.
The two contrasts are run 1 versus later runs and persistent error versus
always correct mirror. Selection on frozen errors is descriptive.
The adjusted swap gap uses additive participant, arm, previous movement,
following movement and position indicators. It is not a causal effect.

## Findings

All 62 participants, 372 scans and 1488 arm events passed. Persistent
swaps affected 39 of 248 first run events versus 100 of 1240 later.
The gap was 7.66 percentage points (95 percent interval 2.82 to 12.50),
or 7.11 points after schedule adjustment (point estimate only).
Run 1 minus later measured evidence at 6 through 20 seconds was
negative 0.045 (negative 0.140 to 0.054). Predicted context differed
by positive 0.012 (negative 0.010 to 0.032).

Across all 139 errors the event mean evidence at 6 through 20 seconds
was positive 0.240, or 0.084 after subtracting context. These projections
are not the frozen classifier scores. For 67 discordant pairs in 40 people,
the participant weighted error minus correct difference was negative
0.187 (negative 0.413 to 0.053), or negative 0.171 after subtraction
(negative 0.390 to 0.061). The 12 through 16 second window showed
0.231 versus 0.482, difference negative 0.251 (negative 0.482 to
negative 0.007). This interval is not adjusted for multiple windows.
It is a timing hypothesis, not an established mechanism. Schedule and
additive overlap alone look insufficient. Test whether subject specific
evidence and frozen margins diverge on the same events before changing
the decoder. Do not infer movement execution from imaging alone.

## Participant signal recovery

[Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-recovery)
used [unsigned projections](../findings_2026-08-18_interpretation/kaggle/arm_recovery/recovery.py)
and reproduced the signed scores for all 1488 arm events after prediction.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/arm_recovery.results.json).
The comparison uses this frozen prediction archive only. Each test run
uses five other labeled runs, including future runs for run 1.

Replace predicted arm classes only, choosing forearm for positive mean
projection at 6 through 20 seconds and upper arm for negative. Keep ties.
The stricter rule requires matching signs at 6 through 10, 12 through 16
and 18 through 20 seconds. Persistent means swapped in all five fits.
New persistent swaps include events previously correct in some fits.

Full replacement corrected 92 of 139 (31 of 55 forearm, 61 of 84 upper
arm), but introduced 351 persistent swaps, 296 previously always correct.
Arm accuracy fell from 82.49% to 71.34% (change in points: negative 11.14,
95% participant bootstrap interval negative 14.64 to negative 7.42).
The stricter rule corrected 69 and introduced 219, leaving 77.07% accuracy.
Forearm recall fell from 85.51% to 61.80% under full replacement, while
upper arm recall changed from 79.46% to 80.89%.

Full replacement corrected 22 of 39 first run errors and 70 of 100 later.
Run 1 accuracy fell from 76.85% to 68.47%, later accuracy from 83.61%
to 71.92%. The mean swap gap narrowed by 3.31 points (95% interval
negative 4.73 to positive 11.24). The stricter rule narrowed it by
0.40 points (negative 6.55 to positive 7.34). Intervals resample 62
participants 10000 times. Neither comparison explains the run 1 excess.
Retain the frozen decoder. These are retrospective corrections, not a
validated rule for identifying errors or an upper bound on recovery.

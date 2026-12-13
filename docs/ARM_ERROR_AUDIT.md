# Forearm and upper arm errors

Exploratory analysis, 2026-12-12. The frozen joint SVM was unchanged.
The recovery audit passed for both rules, 30 subject folds, 62 participants,
372 runs and 2,976 events. Every event was linked to its original task schedule
after verifying all 372 file hashes. Five predictions per event share data.
Average their indicators before comparing participants. Triples in the JSON give
the estimate and 95% percentile limits from 20,000 participant resamples with
seed 20261212. These intervals condition on fitted models and do not adjust for
exploration or overlapping training samples.

## Findings

An arm swap means predicting the other arm class among all true arm events.
Independent swap rates were 15.70% for arms and 8.01% for legs. The paired gap
was 7.69 percentage points (4.81 to 10.70). It was positive in 45 of 62 people.
Keeping only the historical QC60 gives 15.17% arm swaps. Of 1,488 arm events,
139 were swapped in every seed, accounting for 695 of 1,168 repeated arm swaps.

The upper arm to forearm rate exceeded the reverse by 4.62 points (negative
1.26 to positive 10.81). The signed difference across people correlated between
odd and even runs (r = 0.618, interval 0.391 to 0.782). This suggests individual
bias, with insufficient evidence for a universal directional shift. Complete
run assignment reduced swaps to 11.96% using known class counts.

Compare each of two forearm events with each of two upper arm events within
a run using the forearm minus upper arm decision score. Count ties as half.
This diagnostic AUC uses true labels for scoring only. It is distinct from
four class accuracy. Arm AUC was 0.889 versus 0.948 for legs. Arm AUC in run 1
was 0.806 versus 0.906 later (difference negative 0.100, interval negative
0.172 to negative 0.033). Both arm classes had about 7.6 points more swaps in
run 1. Complete run assignment left an 11.48 point first run excess.
An additive regression with participant and full ordered task sequence fixed
effects estimated a 7.77 point independent swap excess and a 0.128 AUC loss.
These adjusted values are descriptive. Sparse schedule overlap limits inference.
Run 1 was highlighted after inspecting results. Verify acquisition chronology.

Second versus first mirrored arm occurrence differed by negative 0.70 points
(negative 3.17 to positive 1.77). Context entries pair occurrences with a
particular neighbor against their mirror without it. Before and after contrasts
are redundant under reversal. Upper arm following rest showed 12.32 points
more swaps across 125 pairs. Boundary position and rest are confounded.
All context comparisons are exploratory.

## Next checks

Keep every run in headline results. Verify scan order and motion coverage.
Compare within participant differences in framewise displacement, signal change
and arm contrast reliability for run 1 versus later runs with legs as a control.
Check whether timing or motion explains the contrast loss before changing preprocessing.
For individual bias, test whether a calibration offset estimated from a separate
labeled run predicts the direction of error on later runs. Keep calibration separate
from independent decoding. Neither learning, motion nor anatomy is established
by these predictions. Any improvement requires untouched confirmation.

## Reproduction

Run from the repository with Python, NumPy, SciPy and scikit learn.

```sh
python scripts/audit_arm_errors.py "/Users/USER/Documents/New project/status_2026-12-12_prediction_recovery/prediction_recovery.json" "/Users/USER/Documents/New project/status_2026-09-25_schedule_audit/events"
```

Compare with findings_2026-08-18_interpretation/experiments/arm_errors.results.json.
Floating point regression results can vary slightly by platform.

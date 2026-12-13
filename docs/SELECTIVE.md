# Selective personalization

2026-12-13. [Private Kaggle run](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-selective)
version 1 completed. [Source](../findings_2026-08-18_interpretation/kaggle/selective/selective.py)
and [aggregate results](../findings_2026-08-18_interpretation/experiments/selective.results.json).
Reproduce with `kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/selective`
with authorized access to the two input kernels. Keep private_audit.csv private.

The [personal contrast](ARM_RESPONSE.md) favored the correct class in 92
of 139 persistent swaps. This is not a usable selection criterion.
For each of 30 frozen fits, train a regularized logistic rule on the other
participants in that same validation fold. Neither base nor selection fit
trains on the target person. The personal contrast itself uses five other
labeled runs, potentially future runs. This is exploratory offline analysis.
Fit on disagreements involving true arms, apply to all disagreements with
predicted arms without access to test truth. Leg errors cannot be corrected
by swapping arm classes. Inputs include decision margins, predicted side,
run 1 indicator, contrast strength, temporal windows and variability.
Thresholds refer to model scores, not validated probabilities.

| Switch threshold | Recovered in any fit of five | All five | Previously always correct harmed in any fit | All five harmed | Arm accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| No switch | 0 | 0 | 0 | 0 | 82.49% |
| 0.50 | 40 | 1 | 89 | 2 | 82.39% |
| 0.80 | 4 | 0 | 7 | 0 | 82.59% |

Across 7440 repeated arm decisions the cautious rule corrected 21 and
broke 13. Its gain was 0.11 percentage points (95% interval negative 0.11
to positive 0.32, 10000 participant resamples). The run 1 swap excess
fell from 7.58 to 7.42 points, a reduction of 0.16 (negative 0.39 to
positive 0.77). Neither rule meets the preservation objective.

## Unresolved events

47 events across 32 people: 24 forearm, 23 upper arm, 17 in run 1.
In the 6 to 10, 12 to 16 and 18 to 20 second windows respectively, 7,
4 and 4 favored the correct class. For 34 none did. Subtracting estimated
neighbor context left only one positive average. Selection already
conditions on an unfavorable average, so this is not independent evidence
of absent neural activity. For the mirror repetition the frozen classifier
was correct in every fit for 26, persistently swapped for 13 and mixed for
8. The personal contrast correctly classified 34 mirrors. These counts do
not identify the same subset necessarily. Compare discordant repetitions
against both wrong repetitions before proposing another switch rule.
Retain the frozen decoder.

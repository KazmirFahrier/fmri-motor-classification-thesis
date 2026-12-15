# Frozen specialist audit

Protocol recorded during [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-specialist-audit)
before inspecting audit outputs. The [specialist](SPECIALIST.md) was selected
on this cohort. This is a mechanism check, not independent validation.

Reproduce the mirror and count rule with no fitting changes, then implement
the quota check separately by deleting one event at a time. Require exact
agreement, 268 fixes and three losses. Count distinct events and people
affected, and tabulate errors among the other six positions excluding the
routed event and its matching repetition. Do not tune exceptions.

## Controls

1. Retain the same route and use only the missing class if the other seven
   predictions have a unique deficit and no excess. This tests whether
   matching protects the count rule.
2. Retain the same route but use only the matching repetition. This tests
   whether counting protects the mirror rule.
3. Keep the quota check and replace the mirror with the other selected
   movement in the opposite occurrence of the same condition set. By the
   [schedule](../scripts/audit_motor_schedule.py) this swaps the two
   selected positions within each reflected set. No labels select positions.
   This is a deliberately wrong pairing, not a permutation significance test.
4. Retain both checks but route one uniformly random position per run.
   Average over all eight choices exactly, always using original predictions.
   This isolates the value of confidence routing. Counts are expectations.

Use 20,000 paired participant bootstrap draws with all seeds and runs
together for frozen accuracy minus each control. These intervals describe
the observed cohort and fixed predictions, not uncertainty in model search.
Histograms in the aggregate output use zero based bins and count repeated
decisions. Distinct counts are separately labeled. No event records are
published.

## Findings

All 30 folds completed. The separate implementation reproduced every
decision. [Aggregate results](../findings_2026-08-18_interpretation/experiments/specialist_audit.results.json).
Counts span 14,880 decisions across five seeds, not 14,880 distinct events.

| Rule | Accuracy | Fixed | Lost | Frozen minus rule, 95% interval in points |
| :--- | ---: | ---: | ---: | :--- |
| Original D5 | 88.92% | 0 | 0 | 1.51 to 2.08 |
| Frozen mirror and count | 90.70% | 268 | 3 | reference |
| Count alone | 90.15% | 281 | 97 | 0.36 to 0.73 |
| Mirror alone | 90.98% | 412 | 105 | negative 0.60 to 0.03 |
| Wrong pairing | 88.91% | 0 | 1 | 1.51 to 2.08 |
| Uniform routing expectation | 89.36% | 68.50 | 2.75 | 1.09 to 1.60 |

Confidence routing gained 1.34 points over uniform routing. Requiring
the mirror in addition to counts prevented 94 losses at a cost of 13
missed fixes. Mirror alone had a higher point estimate, but the paired
interval includes zero. Wrong pairing deliberately selects a different
movement, so its failure is not a chance baseline.

The 268 corrections affected 151 distinct events across 59 people. In
259 fixes the six positions outside the pair were all correct. The three
losses were forearm versus upper arm swaps on three events in three
people, each in one seed. In every loss the original prediction was
right, the matching repetition was wrong and two of the other six
predictions were wrong. Together these errors created a false deficit
for the class predicted by the mirror. The two checks share predictions
and therefore can fail together. Two lost events were originally correct
in all five seeds. Personal ridge supported the original in only one
loss and also in 96 fixes.

Error counts depend on truth and cannot gate a deployed classifier.
Do not tune around these cases. Retain the frozen candidate for testing
on new participants with the same movement classes, known mirrored
schedule, complete balanced runs and five labeled calibration runs.
The gain does not demonstrate improved independent brain signal decoding.

## Reproduction

Requires authorized access to the private inputs.

```sh
python3 scripts/build_specialist_audit.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/specialist_audit
kaggle kernels status kazmirfahrierniloy/thesis-arm-specialist-audit
kaggle kernels output kazmirfahrierniloy/thesis-arm-specialist-audit -p results/audit
```

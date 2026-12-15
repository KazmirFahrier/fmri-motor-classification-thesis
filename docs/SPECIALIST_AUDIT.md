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

## Reproduction

Requires authorized access to the private inputs.

```sh
python3 scripts/build_specialist_audit.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/specialist_audit
kaggle kernels status kazmirfahrierniloy/thesis-arm-specialist-audit
kaggle kernels output kazmirfahrierniloy/thesis-arm-specialist-audit -p results/audit
```

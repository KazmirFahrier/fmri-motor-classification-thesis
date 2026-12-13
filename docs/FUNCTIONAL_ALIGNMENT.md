# Personal functional alignment

[Private Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-functional-alignment).
Exploratory labeled personalization on the original cohort. Keep the frozen
benchmark separate. Primary outcome is upper arm recall versus the frozen
four class classifier. Check forearm recall, pooled arm accuracy, all event
accuracy and the two controls before recommending a change.

## Findings

Version 1 completed all 30 folds on 62 people. [Reported statistics](../findings_2026-08-18_interpretation/experiments/functional_alignment.results.json).

| Method | Upper arm recall | Forearm recall | Arm accuracy | Pooled four class accuracy |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 79.46% | 85.51% | 82.49% | 86.31% |
| Unaligned arm vote | 79.49% | 85.51% | 82.50% | 86.32% |
| Simple calibration | 82.23% | 88.76% | 85.50% | 87.82% |
| Functional alignment | 84.81% | 86.69% | 85.75% | 87.94% |

Upper arm recall gained 5.35 percentage points over frozen (95% interval
3.52 to 7.28) and 2.58 over simple calibration (0.86 to 4.30). Both
comparisons were positive for all five seeds. Compared with simple calibration
forearm recall fell 2.07 points and combined arm accuracy gained only 0.26
points (negative 0.82 to positive 1.28). Alignment fixed 17 persistent
swaps in all seeds, compared with 34 for simple calibration. First run upper
recall gained 3.39 points over frozen (negative 0.32 to positive 7.42).
The first run question remains open. Prefer alignment for the upper arm
objective only. Test reduced calibration budgets before deployment.

## Protocol

Reuse the 30 original subject splits and training selected representations.
Check frozen scores and predictions, then verify the recovered linear arm
margin against the pairwise SVM. The arm gate never changes. All true upper
arm events count, including those called legs. Predictions use offline run
centering and detrending without target labels or class counts.

For each outer validation person rotate the test run through all six runs.
Only the other five runs supply labeled individual templates, ten events per
class. The reference contains only outer training participants. The first
run analysis can use later calibration sessions and is retrospective.

In each disjoint 4 by 4 by 4 feature patch, center four class means across
classes and normalize their joint Frobenius norm separately for each source.
Find an orthogonal rotation R minimizing squared Frobenius discrepancy
between personal patterns times R and reference patterns, plus squared
distance of R to identity with coefficient one. Solve in the joint span
and apply the rotation to the arm margin weight, preserving its norm and
the original intercept. This is local feature alignment rather than direct
anatomical registration. No parameter search.

The arm vote control uses the identical binary margin without alignment.
The simple labeled control blends 90% original margin and 10% personal
forearm versus upper arm contrast matched to the original weight norm
and centered at the personal arm midpoint. This control differs from the
historical calibrated hierarchy. Report paired differences versus both.

Average repeated outcomes within person before 20,000 participant bootstrap
draws with seed 20261212. Intervals condition on fitted models and this
cohort. Errors fixed or introduced count repeated predictions except the
all seed persistent count. No label free deployment claim.

## Reproduction

Run `python3 scripts/build_functional_alignment.py` to package only.
Push the generated functional_alignment directory in the interpretation
Kaggle folder. Requires the six feature shards and frozen prediction kernel
in the generated metadata. Check alignment.json for stage complete and 30
folds before interpreting results.

# Movement specific arm decoding

[Private Kaggle run](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-movement-specific-arms).
Exploratory comparison on the existing cohort. No new candidate selection.

## Results

Kaggle version 1 passed all 30 replays. [Aggregate results](../findings_2026-08-18_interpretation/experiments/movement_specific.results.json).

| Model | Arm accuracy | Forearm recall | Upper arm recall | All events |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 82.49% | 85.51% | 79.46% | 86.31% |
| Paired | 82.88% | 86.64% | 79.11% | 86.51% |
| Specific | 82.96% | 86.61% | 79.30% | 86.55% |

All events uses pooled predictions rather than an unweighted fold mean.
Specific gained 0.47 percentage points versus frozen (95% interval
negative 0.43 to positive 1.41). Removing shared activity added 0.08
points versus paired (negative 0.32 to positive 0.54). Specific corrected
207 arm decisions while breaking 172 across seeds. Of 139 persistent
swaps, one was fixed in all seeds. In 67 matched pairs, 20 of 335 wrong
decisions were rescued and 11 correct mirror decisions were lost.
Run 1 gained 1.61 points (negative 0.89 to positive 4.11).
Keep the benchmark unchanged. No clear benefit for upper arm recognition.

## Decision rule

Primary endpoint is the accuracy difference on all true arm events between
specific and frozen independent predictions. The arm gate is the frozen
four class prediction. A leg prediction is never changed. The specialist
sees no test labels, event order labels or class counts. Inherited centering
and detrending use unlabeled run features, so this is offline evaluation.

For each frozen outer split replay the recorded grid, smoothing and model.
Check split isolation, record alignment, scores and independent predictions.
Use training statistics to standardize the selected features. For each
training run compute all four differences between the two forearm and two
upper arm events. Divide by two, include both signs, and fit a linear SVM
with C = 0.0001. Score each held out event relative to the training arm
midpoint using the resulting weight vector. Positive selects forearm.

The paired control uses all directions. The specific version removes the
top five uncentered directions of participant mean arms versus legs contrasts
from training differences. Check that the fitted weights are orthogonal to
these directions. This targets a proxy for shared arm activity and might
also discard discriminative information. Compare specific against paired
to isolate this step. Neither method uses the 67 pairs for training selection.

## Reporting

Report all 62 people, 30 folds and five seeds. Average differences within
person before 20,000 paired participant resamples, seed 20261212. Intervals
condition on the fitted models. Report both arm recalls, all event accuracy,
first run versus later, gains and losses, and matched errors separately.
Counts sum repeated predictions unless explicitly labeled as all seeds.
The 67 pairs and 139 persistent errors are selected by baseline failures.
Their rescue rates cannot establish general improvement.

Package with `python3 scripts/build_movement_specific.py` from the repository.
Push the generated movement_specific folder under the interpretation Kaggle
directory with the account owning the frozen input kernels. Training,
prediction and statistics run only on Kaggle. Require stage complete.

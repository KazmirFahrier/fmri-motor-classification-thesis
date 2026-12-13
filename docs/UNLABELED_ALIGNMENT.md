# Unlabeled participant alignment

[Private Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-unlabeled-alignment).
Exploratory comparison on the existing cohort with no target movement labels
in adaptation. The source model is supervised. This requires the same event
selection, known windows and offline preprocessing as the original task.
No prior scans corresponds to the frozen control. Unlabeled alignment still
requires additional scans.

## Results

Version 1 completed all 30 folds. [Kaggle statistics](../findings_2026-08-18_interpretation/experiments/unlabeled_alignment.results.json).

| Adaptation | Runs | Upper arm recall | Forearm recall | Arm accuracy |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0 | 79.46% | 85.51% | 82.49% |
| Covariance | 2 | 79.90% | 84.21% | 82.05% |
| Pseudo labels | 2 | 82.16% | 84.36% | 83.26% |
| Labeled | 2 | 83.75% | 86.32% | 85.03% |
| Covariance | 5 | 79.95% | 83.87% | 81.91% |
| Pseudo labels | 5 | 82.82% | 84.27% | 83.55% |
| Labeled | 5 | 84.81% | 86.69% | 85.75% |

Five run covariance trailed labeled alignment by 4.87 percentage points
(95% interval 3.31 to 6.51). Five run pseudo labels improved upper recall
over frozen by 3.36 points (1.83 to 4.92) but trailed labeled alignment by
1.99 (0.81 to 3.41). Combined arm accuracy gained 1.06 points versus frozen
(negative 0.04 to positive 2.19). No budget met the planning criterion.

With the first two runs used for adaptation and runs 3 through 6 for testing,
upper recall was 81.41% frozen, 81.61% covariance, 82.30% pseudo labels and
83.91% labeled. The pseudo label gain over frozen was uncertain. Retain two
labeled runs when feasible. Treat pseudo labels as exploratory.

## Protocol

Reuse the [frozen arm alignment](FUNCTIONAL_ALIGNMENT.md) source models,
predicted arm gate and patch rotation. The primary method applies empirical
covariance of the participant's unlabeled event vectors to the four normalized
source class directions. This yields four response maps without assigning
any target events to classes. The reference applies training covariance to
the same directions. Align these local maps with the fixed orthogonal
rotation and identity penalty. The secondary method uses softmax weights
from the frozen decision scores to form four participant templates. The
weights are pseudo labels, not calibrated probabilities.

Use all five or all ten pairs of other runs for each target, as in
[calibration efficiency](CALIBRATION_EFFICIENCY.md). The target run never
contributes to its own alignment. Average correctness across choices rather
than taking an ensemble vote. Also compare runs 3 through 6 after the first
two runs, and run 6 after the first two or five. The original preselected
arm and leg event windows are a prerequisite; this does not demonstrate
decoding arbitrary continuous unlabeled recordings.

Primary comparison is upper arm recall with five unlabeled covariance runs
versus five labeled runs. Keep the prior planning tolerance of two percentage
points using the lower paired 95% interval endpoint. Other comparisons are
exploratory. Average within each participant then resample participants
20,000 times using seed 20261212, conditional on the trained models.
Check forearm recall, arm accuracy and all event accuracy. Comparisons use
the same 30 outer splits. Verify the original predictions and binary arm
votes, identity rotation and first fold calibration order reversal.
Load the labeled alignment comparators only after finalizing all predictions.

## Replay

Use `python3 scripts/build_unlabeled_alignment.py` to package the private
Kaggle script in the interpretation folder under kaggle/unlabeled_alignment.
Only Kaggle performs training, alignment, inference and scoring. Verify stage
complete and all 30 folds in unlabeled.json. The subset axis follows
lexicographic order of calibration run combinations excluding each target.

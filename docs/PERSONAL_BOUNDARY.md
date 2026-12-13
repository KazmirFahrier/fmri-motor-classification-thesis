# Participant specific arm boundaries

[Private Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-personal-boundary).
Follow up to [score separation and bias](SPATIAL_CORRESPONDENCE.md).
Exploratory analysis on the same cohort. The primary contrast is D versus
alignment alone on upper arm recall with two labeled runs. Check forearm
recall and pooled arm accuracy for tradeoffs. Other comparisons are
exploratory without adjustment for multiple testing.

## Results

Version 1 completed all 30 folds on 62 people. [Kaggle summaries](../findings_2026-08-18_interpretation/experiments/personal_boundary.results.json).
Percentages averaged across all eligible calibration choices. Suffix is
the number of labeled runs. Calibration denotes the simple labeled blend.

| Method | Upper recall | Forearm recall | Arms | Overall |
| --- | ---: | ---: | ---: | ---: |
| frozen | 79.46 | 85.51 | 82.49 | 86.31 |
| vote | 79.49 | 85.51 | 82.50 | 86.32 |
| aligned1 | 82.74 | 85.86 | 84.30 | 87.22 |
| A1 | 80.55 | 86.20 | 83.37 | 86.75 |
| B1 | 80.28 | 86.23 | 83.26 | 86.69 |
| C1 | 81.19 | 86.81 | 84.00 | 87.07 |
| D1 | 81.61 | 87.67 | 84.64 | 87.39 |
| aligned2 | 83.75 | 86.32 | 85.03 | 87.58 |
| A2 | 81.03 | 86.17 | 83.60 | 86.87 |
| B2 | 81.13 | 86.97 | 84.05 | 87.09 |
| C2 | 82.59 | 87.43 | 85.01 | 87.57 |
| D2 | 83.14 | 88.20 | 85.67 | 87.90 |
| aligned5 | 84.81 | 86.69 | 85.75 | 87.94 |
| A5 | 81.59 | 86.05 | 83.82 | 86.98 |
| B5 | 82.93 | 88.55 | 85.74 | 87.94 |
| C5 | 84.84 | 88.36 | 86.60 | 88.37 |
| D5 | 85.94 | 89.46 | 87.70 | 88.92 |
| calibration1 | 78.98 | 85.38 | 82.18 | 86.16 |
| calibration2 | 80.50 | 87.46 | 83.98 | 87.06 |
| calibration5 | 82.23 | 88.76 | 85.50 | 87.82 |

The primary D2 upper arm difference versus alignment alone was negative
0.61 percentage points (95% interval negative 2.46 to positive 1.41).
When calibrating on runs 1 and 2 and testing on 3 through 6, D2 instead
gained 1.45 points (negative 0.85 to positive 3.83). Neither establishes
a reliable upper arm gain. D5 improved combined arm accuracy by 1.95
points (0.86 to 3.09), with gains across all seeds. Its upper arm gain
of 1.13 points was uncertain (negative 1.42 to positive 3.87).
The chronological D5 run 6 combined gain was 2.42 points (negative
0.16 to positive 5.08). Treat D5 as a candidate for confirmation.

## Methods

Use the original predicted arm gate. Only decisions between the two arm
classes can change. Recover the signed forearm versus upper arm SVM margin.
The frozen four class decision and unmodified binary arm vote are separate
controls. Include the archived simple calibration and alignment controls.

* A corrects bias by subtracting the mean calibration arm margin multiplied
  by k/(k+1), where k is the number of labeled runs.
* B changes separation using a ridge update to the binary weight vector.
  Center the calibration arm features and the residual between signed unit
  targets and original margins. Solve in sample space with penalty equal to
  the mean diagonal of the centered Gram matrix. Keep the intercept.
* C applies A to the updated B margin.
* D starts from the aligned arm weight, then applies B and A. Labels for
  all four classes are used for alignment, arm labels alone for correction.

No hyperparameter sweep. Use all calibration choices for one, two and five
labeled runs. For each target, average correctness across the five, ten
or one possible choices respectively. Scores are offline, using known event
windows, with no target run in calibration. Also score chronological first
runs for calibration and later runs for testing. Use run 6 to compare all
budgets. Initial two runs allow testing runs 3 through 6.

Require exact replay of frozen and arm vote predictions and prior alignment
correct counts and chronological predictions. Average over seeds and choices
before paired participant bootstrap with 20,000 draws and seed 20261212.
Intervals condition on the fitted models. Pooled accuracy differs slightly
from unweighted fold averages.

## Replay

Package with `python3 scripts/build_personal_boundary.py`. Push the generated
personal_boundary Kaggle folder with the archived private sources attached.
Only Kaggle runs numerical analysis. Require complete stage and 30 folds
in boundary.json. Prefix predictions are negative one before the test period.

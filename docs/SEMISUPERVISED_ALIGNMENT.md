# Semi supervised functional alignment

[Private Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-semisupervised).
Exploratory follow up to [unlabeled adaptation](UNLABELED_ALIGNMENT.md)
and [calibration efficiency](CALIBRATION_EFFICIENCY.md).

| Experiment | Labeled | Unlabeled | Choices per target |
| --- | ---: | ---: | ---: |
| A | 1 | 4 | 5 |
| B | 2 | 3 | 10 |
| C | 1 | 1 | 20 |
| D | 2 | 2 | 30 |

## Results

Kaggle version 1 completed all 30 folds with the original 62 people.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/semisupervised.results.json).

| Method | Upper recall | Forearm recall | Arm accuracy | Overall accuracy |
| --- | ---: | ---: | ---: | ---: |
| One labeled | 82.74% | 85.86% | 84.30% | 87.22% |
| Two labeled | 83.75% | 86.32% | 85.03% | 87.58% |
| Five labeled | 84.81% | 86.69% | 85.75% | 87.94% |
| A | 83.38% | 85.55% | 84.46% | 87.30% |
| B | 83.85% | 85.88% | 84.87% | 87.50% |
| C | 83.10% | 85.48% | 84.29% | 87.21% |
| D | 83.82% | 85.88% | 84.85% | 87.49% |

B and D met the tolerance averaged across choices. Their upper recall gains
versus two labeled alone were 0.11 and 0.08 points, with both intervals
including zero. A and C gained 0.63 and 0.36 points versus one labeled.
The upper limits of their deficits versus five labeled were 2.15 and 2.50
points, outside the planning threshold.

On chronological run 6, B reached 84.19% upper recall versus 82.58% for two
labeled and 85.32% for five. None met the tolerance in this smaller comparison.
On runs 3 through 6, C reached 83.39% versus 83.15% for one labeled and
83.91% for two. Prefer two labeled alone for efficiency. Additional unlabeled
scans may warrant consideration when already available.

## Decision rules

Compare upper arm recall with five labeled runs. Retain the planning rule
that the lower paired 95% interval endpoint must be at least negative two
percentage points. This is exploratory, not formal equivalence. Also compare
each method with the same label budget without additional scans to isolate
the contribution of unlabeled data. Report forearm and combined arm outcomes.
The four comparisons share the same participants and are not adjusted for
multiple testing.

## Design

Use the frozen source classifier, offline event preprocessing and original
predicted arm gate. For each target run, consider all disjoint choices from
the other five runs. Form four personal class means from the labeled runs.
Separately compute weighted class means using softmax of source decision
scores on the unlabeled events. Use equal total weights for these two
templates for each movement. No true class labels from the unlabeled or
test runs enter adaptation. Known motor event windows are still required.

Reuse the prior patch rotations, identity penalty and source arm hyperplane.
Average correctness across choices before averaging seeds and resampling
participants (20,000 draws, seed 20261212). Do not ensemble decisions.
The chronological comparison labels the first runs, takes the next runs
unlabeled and tests only later runs. All four budgets share run 6.
C also permits testing runs 3 through 6, D runs 5 through 6.
One run contains only two upper arm events per person.

## Replay

Package using `python3 scripts/build_semisupervised.py`. Run the generated
semisupervised folder under the interpretation Kaggle directory on Kaggle.
The frozen replay and original arm vote must match the archive. Require
stage complete and 30 folds in semi.json. Choice index follows lexicographic
order of labeled combinations then unlabeled combinations excluding the
test run. Prefix predictions before the test period are negative one.

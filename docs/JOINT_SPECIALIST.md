# Regional D5 with the mirror and count specialist

Protocol recorded during [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-joint)
before inspecting joint outcomes. This combines [regional detail](REGIONAL_DETAIL.md)
and the [specialist](SPECIALIST.md) on the same 62 people. It requires
five labeled calibration runs, a complete target run and the known mirrored
schedule. This is exploratory personalization, not independent validation.

## Primary comparison

Add one quarter of the personal regional score to the signed D5 arm margin.
Keep the arm versus leg choice. Recompute minimum signed confidence using
the new winning arm and its original margins against each leg. Route the
least confident event in each run, breaking ties by choosing the latest.
Use the matching repetition only if it predicts the unique class missing
from the other seven predictions under the two per class design.
Compare full coverage accuracy with the frozen specialist. Report losses
even for a positive net change. No tuning or search over weights.

The replay must reproduce all original D5 confidence scores, 13,496
correct decisions with three losses from D5 for the frozen specialist,
and 13,281 correct with 52 losses from D5 for regional prediction alone.
The 14,880 decisions represent 2,976 events across five seeds.
Use paired percentile intervals from 20,000 participant bootstrap draws,
retaining all runs and seeds. Only run six uses earlier calibration alone.

## Controls

Repeat the combined rule with the original confidence routing to isolate
the effect of rerouting. Separately veto proposed forearm to upper arm
or reverse changes when the personal regional score at the event being
overwritten disagrees with the proposal. Test this on both original and
regional bases. The veto leaves other transitions unchanged. These
secondary comparisons are descriptive without multiplicity adjustment.

## Results

[Aggregate results](../findings_2026-08-18_interpretation/experiments/joint.results.json).
Version 1 passed the archived replay, all 30 folds and all 62 regional
checks. No events were excluded. All fix and loss counts in this table
use original D5 as the reference across the five repeated seeds.

| Method | Overall | Arms | Forearm | Upper arm | Fixed | Lost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| D5 | 88.92% | 87.70% | 89.46% | 85.94% | 0 | 0 |
| Frozen specialist | 90.70% | 89.50% | 90.89% | 88.12% | 268 | 3 |
| Frozen with regional veto | 90.45% | 89.01% | 90.43% | 87.58% | 228 | 0 |
| Regional D5 alone | 89.25% | 88.37% | 90.11% | 86.64% | 102 | 52 |
| Joint, original routing | 90.96% | 89.99% | 91.42% | 88.55% | 337 | 33 |
| Joint, updated routing | 91.12% | 90.28% | 91.72% | 88.84% | 357 | 30 |
| Joint with regional veto | 90.71% | 89.48% | 91.00% | 87.96% | 319 | 52 |

The primary joint model gained 0.42 percentage points over the frozen
specialist (paired 95% interval 0.20 to 0.63). It fixed 99 and lost 37
relative to that specialist. Among participants 34 improved, six declined
and 22 tied. Arm accuracy gained 0.78 points (0.35 to 1.20). Updating
confidence changed the routed event in 237 of 1,860 run decisions.
Run six accuracy was 90.93%, a change of 0.44 points (−0.08 to 1.01).
Only this run has entirely earlier calibration.

The secondary veto on original D5 prevented all three specialist losses
but blocked 40 useful corrections. Of 230 changes from D5, 228 fixed an
error and two remained wrong. Across seeds 53 participants improved,
nine tied and none declined. This does not preserve every correct frozen
specialist prediction. The veto on regional D5 also avoided any additional
loss relative to regional D5, but inherited its 52 losses from original D5.

Overall participant intervals are 87.65% to 93.86% for the joint model
and 86.97% to 93.22% for the original D5 veto. Neither establishes a
population floor above 90% or guarantees zero losses on new data.
Freeze both candidates separately for confirmation without retuning.

## Reproduction

Use authorized private inputs and the historical atlas matching the
builder checksum. Keep the staged folder outside the repository.

```sh
python3 scripts/build_joint.py "$ARCHIVED_ATLAS_PATH" "$PRIVATE_STAGE"
kaggle kernels push -p "$PRIVATE_STAGE"
kaggle kernels output kazmirfahrierniloy/thesis-arm-joint -p results/joint
```

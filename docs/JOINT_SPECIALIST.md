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

## Reproduction

Use authorized private inputs and the historical atlas matching the
builder checksum. Keep the staged folder outside the repository.

```sh
python3 scripts/build_joint.py "$ARCHIVED_ATLAS_PATH" "$PRIVATE_STAGE"
kaggle kernels push -p "$PRIVATE_STAGE"
kaggle kernels output kazmirfahrierniloy/thesis-arm-joint -p results/joint
```

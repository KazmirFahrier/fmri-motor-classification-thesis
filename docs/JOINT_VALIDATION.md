# Publication audit of the two frozen candidates

2026-12-15. [Kaggle replay](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-joint-validation).
The original [joint outcomes](JOINT_SPECIALIST.md) were known when this
plan was written. This is a post discovery robustness analysis, not a
prospective registration or independent cohort. Do not change either rule.

## Protocol

Pin the public joint script to SHA256
`15826a386228049052bcb0a198b5ce358eb464ac6e5d97ac4298db5029265a96`.
Recompute D5 and regional scores. Check person isolation and exactly one
validation appearance per event per seed. Reimplement final routing,
quota and veto using scalar decisions and literal counts, requiring
identical labels for both candidates. The underlying fits are shared;
this checks the decision logic, not the entire pipeline independently.

Use all 62 people, six complete runs, 48 events per person and five
repeated seeds. No QC exclusions. Calibration uses five other labeled
runs. Run six alone uses only earlier labels but not an untouched cohort.
Report class recalls, macro F1, MCC, confusion matrices (true rows,
predicted columns in left leg, right leg, forearm, upper arm order).
A balanced design makes full coverage accuracy equal to balanced accuracy.

Two focal comparisons reflect different aims: joint versus frozen
specialist for accuracy, veto versus original D5 for improvement with
preservation. Also show both against both references and each other.
Require zero lost correct D5 decisions for empirical preservation.
Count people with any loss, not only net declines.

Average within person across seeds. Use 50,000 paired participant
bootstrap draws (seed 20261215), percentile 95% intervals and Bonferroni
97.5% intervals on the two focal gains. Test paired net correct counts
by exact two sided participant sign flips via dynamic programming.
Use Holm adjustment across the two comparisons. Separately apply Holm
to exact two sided sign tests excluding ties. Report seed variation,
first and sixth run sensitivity and omission of one person's scores at
a time without refitting. No event level significance tests.

These tests assume independent participant clusters and, for swaps,
exchangeable model outcomes under the null. Shared training folds,
cohort reuse and selection across previous experiments limit inference.
Intervals condition on fitted predictions. Adjustment covers only the
two stated contrasts, not the research history. For zero observed losses
show a one sided exact 95% upper risk bound for any loss per participant
under an illustrative independent participant model, not a guarantee.

## Independent cohort gate

Require independent participants, exact four movement labels, compatible
imaging and timing, five labeled calibration runs and a separate target
run with two events per class in verified mirrored order. Confirm no
participant overlap, freeze mapping and preprocessing and verify access
before scoring. Do not infer movement from schedule or rename hand or
finger actions as forearm. See [earlier screening](EXTERNAL_CONFIRMATION.md).

### Search update

On 2026-12-15 searched indexed OpenNeuro, dataset repositories and
publications for whole body somatotopy, forearm and upper arm, elbow,
shoulder and leg motor fMRI. The [exact task](https://github.com/OpenNeuroDatasets/ds004044)
is the discovery dataset. [HCP](https://www.humanconnectome.org/hcp-protocols-ya-task-fmri)
has no separate forearm and upper arm labels.
[ds003684](https://github.com/OpenNeuroDatasets/ds003684) studies
finger sequences. The [auxiliary session test](REGIONAL_DETAIL.md)
has different classes and fixed order. No eligible independent cohort
was verified. This is a bounded search, not evidence none exists.

## Secondary sensitivity plan

Separate [Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-joint-sensitivity)
using the [earlier exclusion list](../experiments/confirmation/frozen_protocol.json)
for QC60 scoring only. Do not refit. Compare joint with frozen specialist
and veto with D5. These are secondary checks, not replacement endpoints.
For run six only, keep predictions and five earlier calibration runs
fixed. Within each person and condition set exchange the two labels
together with their repetitions, identically across seeds. Compute the
exact upper tail over 124 binary exchanges. This conditions on selected
positions and set membership. It assumes exchangeability and does not
test arm versus arm within a set: each set contains a leg and an arm.
The result is not a full pipeline randomization or independent validation.

## Reproduction

Use the private inputs, historical atlas and a new staging directory
outside the repository. Do not commit the staged script.

```sh
python3 scripts/build_joint_validation.py "$ARCHIVED_ATLAS_PATH" "$PRIVATE_STAGE"
kaggle kernels push -p "$PRIVATE_STAGE"
kaggle kernels output kazmirfahrierniloy/thesis-joint-validation -p results/validation
python3 scripts/build_joint_sensitivity.py "$ARCHIVED_ATLAS_PATH" "$SECOND_STAGE"
kaggle kernels push -p "$SECOND_STAGE"
kaggle kernels output kazmirfahrierniloy/thesis-joint-sensitivity -p results/sensitivity
```

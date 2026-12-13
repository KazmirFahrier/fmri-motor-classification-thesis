# Confirmation Audit And Protocol Amendment

Recorded: 2026-09-25. This is a dated amendment after inspecting the joint confirmation
and the historical two draw null smoke result. It is not a retrospective registration.
Frozen historical results and the original null implementation remain unchanged.

## Recovered Evidence

The owning Kaggle account reports both archived kernels complete. Their JSON outputs
were recovered into `findings_2026-08-18_interpretation/experiments/` and checksummed.
The audit script verifies summary arithmetic, 62 subject entries per prediction rule,
30 outer scores, candidate order, selected counts, rounded anchors, and six overlapping
observed folds. It does not rerun the original imaging extraction or training.

| Joint nested selection | Fold mean balanced accuracy | Subject mean balanced accuracy |
| --- | ---: | ---: |
| Independent decisions with target run adaptation | 0.8627083333 | 0.8631048387 |
| Complete run balanced assignment | 0.8929482323 | 0.8932795699 |

These joint results are reported regardless of being slightly below the separate
24 cubed smoothing result. The older 0.8639 and 0.8959 estimates remain identified as
the earlier, narrower comparison, not the outcome of joint selection.

The historical smoke null observed mean was 0.8642045455 on six seed 11 folds. All six
scores exactly match the joint output. Its two shuffled scores were 0.2411616162 and
0.2611742424, giving p = 1/3. Two draws cannot establish significance at 0.05.

## Acquisition Design Correction

The [dataset paper](https://www.nature.com/articles/s41597-022-01644-4) describes two
condition sets. Its [experiment source](https://github.com/BNUCNL/WholebodySomatotopicMapping/blob/master/MRI_EXP/fmri_motor.m)
implements a mirrored second half. All 372 event files from the public 2.0.3 snapshot
were downloaded and independently checked: every run follows this structure. The
audit stores URLs and SHA256 hashes, plus the 2,976 selected event records.

Within the four selected classes, left leg and forearm share one condition set;
right leg and upper arm share the other. Repeated event onsets sum to 448 seconds,
or 224 TRs. Arbitrary within run shuffling breaks both set membership and paired
repetition labels. The old shuffle is therefore retained as a diagnostic only.
It must not be expanded and presented as the design preserving confirmatory null.

## Amended Conditional Null

Condition on the observed selected event slots and condition set membership. For
each subject and run, independently choose whether to exchange left leg with
forearm, and whether to exchange right leg with upper arm. Apply each exchange to
both mirrored occurrences. These four equally likely arrangements preserve the
observed selected slots, class counts, condition sets, and repetition linkage.

This tests label information beyond the conditioned set structure. Its empirical
null need not be centered at 0.25. It does not test every component of four class
information or eliminate effects of adaptive exploration of this cohort.

Use 200 draws, seed 20260824, the existing nine candidates, fixed C = 0.0001, six
seed 11 outer folds, and four inner folds. Repeat inner candidate selection on every
draw. Compare the observed six fold mean with shuffled six fold means using the
plus one p value. The 30 fold headline estimate remains a separate statistic.

The generated CPU kernel checks its complete record digest against the downloaded
event schedules, validates mirrored groups, and requires each observed fold score and
selected candidate to reconstruct the old smoke result. It writes partial fold
outputs and a final result with source and record provenance. A failed guard stops
the run. The numerical model and candidate list are not changed by this amendment.

## Claim Corrections

1. Report both target run centering and per lag event time detrending. These use
   unlabeled target events and are exceptions to training partition only estimation.
2. The internal conventional SVC uses fixed C = 0.0001 and default uniform class
   weights, not nested C selection or explicit balanced weights.
3. A confidence interval spanning zero is not evidence of equivalence. No equivalence
   margin or equivalence test was specified.
4. Legacy neural failures do not establish that neural architectures generally fail.
   Cross pipeline differences cannot isolate architecture effects.
5. QC60 and the final candidate families followed cohort exploration. Repeated nested
   folds are not independent new cohorts and do not erase research level selection.
6. The frozen protocol's historical routing of online inputs to the independent
   decoder is not a validated online deployment claim. Full target run adaptation
   cannot operate on unseen future events. A causal variant remains untested.
7. The joint output lacks individual event predictions and per fold selected candidates.
   Its logs contain the latter; final reproducibility should preserve both explicitly.

## Completed Conditional Test

Kaggle accepted version 1 of `kazmirfahrierniloy/thesis-design-aware-conditional-null`
on 2026-09-25 and subsequently reported it complete. Outputs were retrieved on
September 25 and the publication records finalized on September 26. All 200 draws
completed over six folds. The configured run used CPU, not GPU. Retrieved script
SHA256 matches the frozen generated code exactly.

| Statistic | Value |
| --- | ---: |
| Observed six fold balanced accuracy | 0.8642045455 |
| Conditional null mean | 0.4075582386 |
| Conditional null population standard deviation | 0.0133238923 |
| Conditional null maximum | 0.4351325758 |
| Draws at least as large as observed | 0 / 200 |
| Plus one p value | 1/201 = 0.0049751244 |

The observed scores and candidate selections reconstruct exactly. All 200 means
were recomputed from their six fold scores; progress agrees with final output.
The mounted protocol library hash and the event record digest match the frozen
library and public schedule audit. Logs record 62 subjects for each of nine candidates
and no identified failure. Reported analysis runtime was 7,495 seconds, excluding
initial feature loading. The automatic audit is in
`scripts/audit_design_null_outputs.py`; its deterministic output is included in the
publication manifest alongside the raw final and progress artifacts.

This is evidence beyond preserved condition set and repetition structure under
the amended conditional test. The empirical null is not centered at 25 percent.
The p value is finite Monte Carlo resolution, not zero or a smaller bound. The
30 fold headline estimates remain unchanged, and external validation is not implied.

## Remaining Work

The complete legacy suite remains unverified because local cloud placeholder files
blocked the earlier attempt. Targeted audit tests are run separately; no complete
suite or remote CI success is claimed. No imaging was downloaded for this recovery.

Recover or regenerate event predictions without changing any model
choice. Verify the archived feature artifacts rather than redownloading all imaging.
Run a bounded test of target information requirements only after its protocol is
fixed. External confirmation remains necessary; HCP access is not established.

The August HCP protocol is preserved as an historical freeze but is not execution
ready. Before external outcomes are accessed, append an explicit amendment covering
family level resampling when relatives are included, target adaptation exceptions,
the beta map versus event window representation change, the reference space smoothing
terminology, and the exact multiplicity test. External refitting tests algorithmic
replication, not direct transfer of a trained source classifier.

## Reproduction

```bash
python scripts/audit_confirmation_outputs.py \
  --joint findings_2026-08-18_interpretation/experiments/joint_preprocessing_nested.raw.json \
  --null findings_2026-08-18_interpretation/experiments/exact_pipeline_null_smoke.raw.json \
  --output findings_2026-08-18_interpretation/experiments/confirmation_recovery_audit.results.json
PYTHONPATH=scripts python -m unittest discover -s tests -p 'test_confirmation_audit.py'
PYTHONPATH=scripts python -m unittest discover -s tests -p 'test_design_aware_permutation.py'
python scripts/audit_design_null_outputs.py
PYTHONPATH=scripts python -m unittest discover -s tests -p 'test_design_null_outputs.py'
python scripts/build_design_null_kernel.py \
  --output findings_2026-08-18_interpretation/kaggle/design_aware_pipeline_null
```

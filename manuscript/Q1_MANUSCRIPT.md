# Target Run Adaptation and Spatial Preprocessing in Subject Independent Motor Task fMRI

Working manuscript. Not submission ready until every item marked `PENDING` is resolved.

## Abstract

Subject independent decoding of task functional magnetic resonance imaging is vulnerable to optimistic validation and to preprocessing choices that use test set structure. We investigated motor task decoding in the complete OpenNeuro `ds004044` cohort of 62 participants, 372 runs, and 2,976 four class movement events. Historical pooled and subject wise neural baselines remained near chance. In 30 repeated nested subject folds, joint selection of spatial grid and smoothing for a linear support vector machine reached `0.8627` independent balanced accuracy and `0.8929` with complete run balanced assignment. Both estimates use unlabeled target run centering and event time detrending; neither establishes online prediction. An earlier, narrower smoothing comparison reached `0.8639`, with paired subject level gain `0.0326` over a frozen temporal hierarchy and a 95 percent bootstrap interval from `0.0159` to `0.0497`. The hierarchy did not show a statistically resolved advantage over a preprocessing matched linear classifier, which does not establish equivalence. Twelve condition decoding reached `0.6838` descriptively. A 200 draw conditional permutation test preserving condition sets and mirrored repetitions yielded six fold observed balanced accuracy `0.8642`, null mean `0.4076`, maximum `0.4351`, and plus one p value `1/201`. In a separate exploratory analysis requiring five labeled calibration runs and the full movement schedule, the joint model reached 91.12% and a regional veto reached 90.45% without observed loss of correct baseline decisions. These results motivate careful reporting of preprocessing and test information requirements. Extensive exploration of this cohort limits confirmatory claims, and architectural or external generalization conclusions remain unestablished.

Keywords: functional MRI; motor decoding; multivariate pattern analysis; preprocessing; subject generalization; transduction; reproducibility

## Highlights

* Full cohort neural baselines remain near chance under subject separation
* Nested native smoothing yields `0.8639` independent balanced accuracy
* Joint nested spatial preprocessing yields `0.8627` independent balanced accuracy
* Design constrained assignment is reported separately from prediction
* Twelve motor conditions extend the analysis beyond the four class subset

## 1 Introduction

Motor task functional magnetic resonance imaging is an attractive setting for multivariate decoding because its cortical organization is structured, its event labels are experimentally controlled, and public cohorts support reproducible analysis. Yet high within cohort accuracy does not necessarily imply generalization to unseen participants. Random sample splits can leak participant identity, repeated events can expose run composition, and preprocessing performed on the complete dataset can transmit test information into training.

The initial version of this project used a hybrid three dimensional convolutional and Transformer model and reported high accuracy on a small subset. That result did not reproduce when the complete cohort and strict participant separation were used. Rather than hide the failure, we treated it as the starting point for a systematic investigation of timing, normalization, spatial resolution, smoothing, response reliability, acquisition quality, conventional multivariate classifiers, temporal hierarchies, and constrained decoding.

The investigation produced three questions. First, which operations create genuinely transferable signal across participants? Second, does a specialized decoder improve on a conventional linear model when preprocessing is matched? Third, how much apparent performance comes from independent prediction versus unlabeled test run adaptation or known run composition?

We investigate these questions using repeated nested participant validation, paired participant inference, historical negative controls, and a full twelve condition analysis. The intended contribution is methodological: quantify the sensitivity of decoding to preprocessing and test information requirements. The available comparisons do not isolate architecture effects across all pipelines. We distinguish independent label decisions, transductive preprocessing, design constrained assignment, and labeled personalization.

## 2 Methods

### 2.1 Dataset

The primary cohort is OpenNeuro `ds004044` version `2.0.3`. The verified analysis set contains 62 participants, six runs per participant, 372 runs, and 2,976 four class events. Each complete run contains two events from each of four movement classes: left leg, right leg, forearm, and upper arm. The full task contains twelve movement conditions and is analyzed separately to test whether conclusions from the four class subset generalize across the broader somatotopic design.

All 62 participants define the primary cohort. Participants `sub-42` and `sub-52` define the QC60 sensitivity analysis following exploratory acquisition and response audits. This exclusion was fixed for subsequent comparisons, but was not selected independently of cohort exploration. Neither participant is removed from the primary estimate.

### 2.2 Event representation

Continuous event sequences were extracted using the frozen hemodynamic offset and length configuration. The four class artifact contains 48 events per participant, eight temporal samples per event, and 13,824 spatial features per sample. Artifact validation confirmed all subjects, labels, run records, tensor shapes, and hashes before modeling.

The primary conventional representation averages the frozen response window after target run preprocessing. Native Gaussian smoothing is applied before spatial resampling. Feature standardization and classifier fitting use training participants only. Target run centering and linear event time detrending are exceptions: they estimate nuisance terms from the unlabeled events of each run separately at every lag, including held out runs.

### 2.3 Prediction protocols

Independent prediction assigns each event label from its feature vector without enforcing test class counts. This is the primary protocol.

Target run centering removes the run mean and linear event time detrending projects out the trend across events, separately at each lag. Both use the unlabeled collection of events from a test run. They are test run adaptation rather than fully inductive preprocessing. The independent decision rule alone does not make the pipeline valid for incomplete or online input.

Balanced assignment uses the known fact that a complete run contains exactly two events per class. It selects the maximum score assignment satisfying that composition. This is a design constrained transductive protocol and is secondary.

Repetition consistency additionally uses paired repetition structure within a complete run. Labeled five run calibration uses target participant labels and is reported separately as personalization.

### 2.4 Validation and model selection

The internal comparison uses six outer participant folds under each of five seeds (11, 23, 37, 51, 71), giving 30 evaluations, with four inner participant folds. The split construction groups by participant. Preprocessing candidates are selected using inner independent balanced accuracy only; SVM regularization is fixed. These repeated evaluations do not represent 30 independent cohorts. The September recovery checked stored summaries, not fresh fitting or raw split manifests.

The internal conventional classifier is a linear SVC evaluated through an exact precomputed linear kernel, with fixed `C=0.0001` and default uniform class weights. The nine candidate representations comprise native smoothing on `24^3` and `32^3` grids and unsmoothed `48^3`. Candidates are evaluated in fixed order, which also breaks selection ties. No additional candidate may be added after joint outcomes are visible. The candidate families themselves followed extensive cohort exploration; inner selection does not remove that research level adaptivity.

### 2.5 Comparators

Comparators include the historical pooled neural model, the historical subject wise neural holdout, a frozen mean window hierarchy, a nested temporal hierarchy, logistic regression, and preprocessing matched linear support vector machines. Comparisons between decoders use identical participant folds and representations whenever the scientific question concerns architecture.

### 2.6 Statistical analysis

The unit of paired inference is participant mean balanced accuracy across repeated held out appearances. Confidence intervals use 20,000 paired participant bootstrap draws with seed `20260824`. The primary result includes all 62 participants, with QC60 reported as sensitivity analysis.

The historical two permutation smoke used unrestricted within run shuffles. A September schedule audit verified that all 372 runs have condition sets and mirrored repetitions, which those shuffles break. The historical null is not treated as confirmatory. The completed amended 200 draw conditional null preserves set membership and jointly exchanges labels across mirrored repetitions. Every draw repeats inner preprocessing selection with fixed SVM settings. It tests the six seed 11 fold mean, not the 30 fold headline statistic. Its null need not equal nominal chance. The dated amendment follows inspection of smoke outcomes and is not an original preregistration; see `docs/CONFIRMATION_AUDIT_2026-09-25.md`.

### 2.7 Exploratory personalization

We analyzed labeled personalization separately from subject independent prediction. D5 adapts the arm discrimination boundary using five labeled runs from the target participant. The frozen specialist reviews the least confident event in each complete run and changes it only when the corresponding mirrored repetition agrees with the unique missing class inferred from the other seven predictions. The joint candidate adds participant weighted regional evidence to the arm margin before updating confidence and applying that rule. The veto candidate instead retains D5 and blocks proposed arm swaps that disagree with regional evidence. Regional weights use validation within the five calibration runs. Only the sixth target run uses exclusively earlier calibration labels.

After discovery we reimplemented the final decision rules and compared joint with the frozen specialist and veto with D5. We resampled participants 50,000 times, keeping runs and seeds together. We report percentile accuracy intervals and Bonferroni adjusted intervals for the two gains. Exact paired sign flips used net correct counts per participant with Holm adjustment across the two comparisons. Inference assumes exchangeable paired outcomes under the null and independent participant clusters. Shared training folds and earlier selection on the same cohort limit these assumptions. The analysis conditions on fitted predictions and does not adjust for the full search history.

### 2.8 External mechanism replication

The HCP Young Adult 2025 motor task is proposed as external mechanism replication. Its five classes are left finger, right finger, left toe, right toe, and tongue. It does not reproduce the original forearm and upper arm labels. Access is not established. The August protocol in `docs/HCP_EXTERNAL_REPLICATION_PROTOCOL.md` remains archived; its unresolved family inference and representation details require an explicit amendment before external outcome access. Refitting on an external cohort would test algorithmic replication, not transfer of a source trained classifier.

### 2.9 Ethics, data, and code

The study reuses public deidentified datasets under their respective data use terms. No new human participants were recruited. Public source code, lightweight result records, split definitions, and reproduction commands are maintained in the project repository. Raw HCP restricted family information will not be published.

## 3 Results

![Protocol separated performance](figures/protocol_separated_performance.png)

**Figure 1. Prediction protocol changes performance and interpretation.** Independent
subject decoding is separated from complete run design constrained decoding. Panel C
shows paired subject bootstrap intervals for nested native smoothing minus the frozen
temporal hierarchy. The independent intervals exclude zero, whereas the assignment
intervals do not. Panel C concerns the earlier smoothing comparison, not the joint
comparison. Bars combine historical holdout, fold mean and subject mean estimates
as identified in the benchmark table; they are not matched causal architecture
contrasts. Legacy holdout performance is not an all participant evaluation.

### 3.1 Historical high accuracy does not reproduce on the full cohort

The full cohort pooled legacy model ended at accuracy `0.2629` and balanced accuracy `0.2648`. The legacy subject wise holdout produced accuracy and balanced accuracy `0.2500`. These negative controls establish that the original `0.8522` subset result is not evidence of full cohort participant generalization.

### 3.2 A frozen hierarchy recovers signal, but not architectural superiority

The frozen nested temporal hierarchy reached independent accuracy `0.8314`. The design constrained complete run decoder reached balanced accuracy `0.8948`, and the conservative mean window hierarchy reached `0.8752`.

When the linear support vector machine received the same smoothing used by the hierarchy, the hierarchy advantage fell to `0.0040`, with a 95 percent interval from `-0.0119` to `0.0198`. This comparison does not establish superiority or equivalence; no equivalence margin was specified.

### 3.3 Nested native smoothing improves independent decoding

Nested native Gaussian smoothing on the `24^3` representation reached independent balanced accuracy `0.8639` and design constrained balanced accuracy `0.8959`. Inner folds selected sigma `1.1` in 10 outer folds and sigma `1.4` in 20. The fixed best independent result was `0.8648`, so the observed cost of nested selection was less than `0.001`.

At participant level, nested smoothing improved over the frozen hierarchy by `0.0326`, with a 95 percent paired bootstrap interval from `0.0159` to `0.0497`. It improved 41 participants, tied one, and reduced performance for 20. The QC60 sensitivity difference was `0.0353`, with interval `0.0180` to `0.0527`.

### 3.4 Spatial resolution remains an active representation variable

Nested selection among `16^3`, `24^3`, `32^3`, and `48^3` unsmoothed grids selected `48^3` in all 30 outer folds and reached independent balanced accuracy `0.8447`. The recovered joint comparison reaches fold mean balanced accuracy `0.8627083333` independently and `0.8929482323` with assignment. Its subject means are `0.8631048387` and `0.8932795699`, respectively. All 62 subject entries are present for each rule. All three unsmoothed anchors reconstruct their published four decimal values. The six observed smoke folds agree exactly with the corresponding joint folds. The joint candidate counts are six for grid24 sigma1.1, eleven for grid24 sigma1.4, eleven for grid32 sigma1.4, and two for grid32 sigma1.8. These summary checks are not a fresh model reproduction.

### 3.5 Full task decoding and representational controls

Independent twelve condition decoding reached `0.6838` against nominal chance `0.0833` and a historical within run shuffled mean `0.0832`. A preprocessing matched smoothed result reached `0.7040`. These are descriptive internal results. The twelve condition and cross contrast permutation analyses also require an exchangeability audit before their null distributions support inferential claims; nominal chance alone does not address the acquisition schedule.

### 3.6 Design preserving conditional null

All 200 draws completed across six outer folds. Observed balanced accuracy was `0.8642045455`; the conditional null mean was `0.4075582386`, population standard deviation `0.0133238923`, and maximum `0.4351325758`. Zero draws reached the observed score, giving the plus one p value `(0 + 1)/(200 + 1) = 0.0049751244`. This is the finite Monte Carlo resolution, not a zero p value or evidence for a smaller reported p value. The observed fold scores and selected candidates exactly reconstruct the archived smoke; scores also match the six overlapping joint folds. Progress and final outputs agree, the event record digest matches the public schedule audit, and the retrieved script hash matches the frozen source. This supports within set label information beyond the preserved schedule under the amended conditional test. It does not replace the 30 fold estimate, erase cohort exploration, or demonstrate external generalization.

### 3.7 Personalized complete run analysis

The second implementation reproduced every final decision across 30 folds. Joint accuracy was 91.12% (95% interval 87.55% to 93.86%), a gain of 0.42 percentage points over the frozen specialist (adjusted interval 0.17 to 0.67; adjusted p = 0.000222). The veto reached 90.45% (86.87% to 93.22%), a gain of 1.53 points over D5 (adjusted interval 1.19 to 1.90; adjusted p < 0.001). The different references reflect accuracy and preservation objectives. Against D5, joint lost 30 correct decisions involving 16 distinct events in 12 participants. The veto corrected 228 decisions and lost none across the five seeds. These counts describe repeated decisions on 2,976 events, not independent samples. See the [personalized table](tables/personalized_validation.md).

Restricting scoring to run six, the joint gain over the specialist was 0.44 points (95% interval −0.08 to 1.01) and the veto gain over D5 was 1.57 points (0.93 to 2.26). The historical QC60 sensitivity estimates were 93.21% and 92.54%, respectively, without refitting. The [conditional schedule check](../docs/JOINT_VALIDATION.md) preserves mirrored positions and condition sets, but cannot isolate discrimination between the two arm classes. Neither candidate establishes population accuracy above 90% or guaranteed preservation.

### 3.8 External replication

No eligible independent cohort was verified for either personalized candidate. An [auxiliary session comparison](../docs/REGIONAL_DETAIL.md) in ds000114 involved finger, foot and lip movements with a fixed order. Its results do not validate arm classification. The proposed HCP analysis concerns a different mechanism and remains unexecuted.

## 4 Discussion

The observed results show that conventional decoding with target run adaptation can perform well in this cohort. The narrower nested smoothing comparison exceeded the frozen hierarchy, but this changes representation as well as classifier. It does not identify smoothing alone as the cause of the difference. Matched comparisons did not resolve a hierarchy advantage, without proving equivalence or general architectural inferiority.

This conclusion changes how the headline accuracy should be interpreted. The independent `0.8639` estimate still relies on unlabeled target run centering. It is suitable when an entire unlabeled run is available before prediction, but it is not an online event by event decoder. The `0.8959` result assumes the complete run class composition and is more transductive still. Neither number should be described without its information requirement.

The negative neural baselines document failures of those implementations and protocols. They do not establish that neural models generally fail or cannot benefit from the corrected representation. The full cohort also exposes participant heterogeneity, including two participants with unstable run level class topography in the exploratory audits.

The twelve condition result argues that the recovered signal is broader than the selected four labels. However, all internal results come from one cohort. The proposed HCP analysis would test whether the preprocessing mechanism transfers to a different motor design, not whether forearm and upper arm labels can be manufactured from finger and toe movements.

### 4.1 Limitations

The primary preprocessing uses unlabeled test run data, including future events relative to any online decision. Balanced assignment additionally uses known class counts. The cohort has repeated observations but only 62 participants. Repeated nested validation does not correct every choice made during extensive exploration of the same cohort. QC60 is an exploratory sensitivity stratum. The original null ignored the mirrored acquisition structure; the completed replacement conditional test answers a narrower question and has finite resolution of `1/201`. Stability maps describe predictive feature consistency but do not establish anatomical causality. No exact four label external replication has been identified, and neither personalized candidate has been tested on an independent cohort.

### 4.2 Conclusion

Subject grouped validation, preprocessing controls, and disclosure of test information requirements materially change the interpretation of motor task decoding. The completed design preserving conditional test supports internal label information beyond the conditioned schedule. The evidence supports further confirmation of target run adaptation and spatial preprocessing, not a general claim that preprocessing dominates architecture. Independent external evidence remains necessary.

## Data And Code Availability

The source cohort is OpenNeuro `ds004044` version `2.0.3`. Code and lightweight result records are available from the public project repository. Large derived artifacts are retained in checksum verified Kaggle datasets. HCP access and restricted family metadata remain subject to HCP data use terms.

## Author Contributions

`PENDING: CRediT roles for every author.`

## Funding

`PENDING: funding statement.`

## Declaration Of Competing Interests

`PENDING: author approved statement.`

## Acknowledgements

`PENDING: dataset creators, infrastructure, and institutional support.`

## References

`PENDING: complete APA reference library generated from verified primary sources.`

# Target Run Adaptation and Spatial Preprocessing in Subject Independent Motor Task fMRI

Working manuscript. Not submission ready until every item marked `PENDING` is resolved.

## Abstract

We studied how preprocessing and access to test information affect motor task fMRI decoding. In 62 participants from OpenNeuro ds004044 (372 runs, 2,976 events), historical neural baselines remained near chance. Across 30 nested participant folds, a linear classifier with spatial preprocessing selected within training folds reached 86.27% balanced accuracy for four movements. Enforcing known class counts raised the estimate to 89.29%. Both procedures used unlabeled data from the complete target run. A separate six fold conditional permutation test supported label information beyond the preserved schedule (p = 1/201). With five labeled calibration runs and known repetition structure, two exploratory personalized models reached 91.12% and 90.45%. In a different five movement task from the Midnight Scan Club (10 participants, 400 test blocks), finer maps reached 62.50% versus 60.75% for spatial averages. Count correction reached 62.75%. Neither gain was statistically conclusive. No independent cohort with the required arm labels and repetition design was verified. The results support offline decoding in the original cohort, not online deployment or external validation of the personalized models.

Keywords: functional MRI; motor decoding; multivariate pattern analysis; preprocessing; subject generalization; transduction; reproducibility

## Highlights

* Full cohort neural baselines remain near chance under subject separation
* Nested native smoothing yields `0.8639` independent balanced accuracy
* Joint nested spatial preprocessing yields `0.8627` independent balanced accuracy
* Design constrained assignment is reported separately from prediction
* Twelve motor conditions extend the analysis beyond the four class subset

## 1 Introduction

Motor task functional magnetic resonance imaging is an attractive setting for multivariate decoding because its cortical organization is structured, its event labels are experimentally controlled, and public cohorts support reproducible analysis. Yet high within cohort accuracy does not necessarily imply generalization to unseen participants. Random sample splits can leak participant identity, repeated events can expose run composition, and preprocessing performed on the complete dataset can transmit test information into training. Small participant samples also leave substantial uncertainty in validation estimates (Varoquaux, 2018). Permutation tests can probe whether classifiers exploit label information (Ojala & Garriga, 2010), but the allowed permutations must respect the acquisition design.

The initial version of this project used a hybrid three dimensional convolutional and Transformer model and reported high accuracy on a small subset. That result did not reproduce when the complete cohort and strict participant separation were used. Rather than hide the failure, we treated it as the starting point for a systematic investigation of timing, normalization, spatial resolution, smoothing, response reliability, acquisition quality, conventional multivariate classifiers, temporal hierarchies, and constrained decoding.

The investigation produced three questions. First, which operations create genuinely transferable signal across participants? Second, does a specialized decoder improve on a conventional linear model when preprocessing is matched? Third, how much apparent performance comes from independent prediction versus unlabeled test run adaptation or known run composition?

We investigate these questions using repeated nested participant validation, paired participant inference, historical negative controls, and a full twelve condition analysis. The intended contribution is methodological: quantify the sensitivity of decoding to preprocessing and test information requirements. The available comparisons do not isolate architecture effects across all pipelines. We distinguish independent label decisions, transductive preprocessing, design constrained assignment, and labeled personalization.

## 2 Methods

### 2.1 Dataset

The primary cohort is OpenNeuro `ds004044` version `2.0.3` (Ma et al., 2022). The verified analysis set contains 62 participants, six runs per participant, 372 runs, and 2,976 four class events. Each complete run contains two events from each of four movement classes: left leg, right leg, forearm, and upper arm. The full task contains twelve movement conditions and is analyzed separately to test whether conclusions from the four class subset generalize across the broader somatotopic design.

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

We tested two components on independent data from the Midnight Scan Club (Gordon et al., 2017; OpenNeuro ds000224). The five movements were left and right hand, left and right foot, and tongue. We fit a separate ridge classifier per participant using the first motor run of sessions 1 through 5. A schedule audit before scoring identified one missing and one imbalanced scan in session 6. We excluded that session for everyone and evaluated sessions 7 through 10 (10 participants, 400 test blocks). This tests neither a transferred classifier nor the original arm labels. The proposed HCP analysis was not performed.

We sampled raw images on the first training grid using header transforms, standardized each scan over time, and removed the block mean and onset trend at each of eight lags spanning 6 to 20 seconds. We compared temporal mean maps with spatial cell averages, then tested a rule that changes only the least confident prediction when the other nine uniquely determine the remaining class under the known counts. We enumerated all 1,024 participant sign patterns for each paired difference, assuming symmetric differences under the null, and adjusted the two tests using Holm (1979). Percentile intervals resampled participants 50,000 times. See the [protocol and amendment](../docs/MSC_REPLICATION.md).

### 2.9 Matched event context analysis

In a separate descriptive comparison we fixed the unsmoothed grid at 24 voxels per axis and the linear SVM penalty at 0.0001. We used the same 30 participant splits and refit each representation. Each decision used either the current event map alone, the current map centered on all completed events including itself (first event unchanged), or the map centered on all eight events. We then added linear onset detrending and finally enforced two predictions per class using the same detrended scores. We averaged repeated decisions within participants and resampled 62 participants with replacement 20,000 times for marginal percentile intervals. All representations use previously denoised scans and known event windows ending ten TRs after onset. Restricting event context does not establish real time performance.

### 2.10 Ethics, data, and code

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

No eligible independent cohort was verified for either personalized candidate. An [earlier comparison](../docs/REGIONAL_DETAIL.md) in ds000114 (Gorgolewski et al., 2013) involved finger, foot and lip movements in fixed order. Neither that task nor the Midnight Scan Club distinguishes forearm from upper arm.

In the Midnight Scan Club, mean maps correctly classified 250 of 400 blocks versus 243 for spatial averages (62.50% versus 60.75%). Maps corrected 38 errors and introduced 31. Five participants improved, three declined and two tied. The paired gain was 1.75 percentage points (95% bootstrap interval −1.25 to 4.75; Holm adjusted p = 0.719). Count correction changed one error to a correct prediction (62.75%; gain 0.25 points, interval 0 to 0.75; adjusted p = 1). The full sequence reached 60.00%, frame change alone 27.50% and position alone 22.25%, against nominal chance of 20%. [Table of estimates and intervals](../docs/MSC_REPLICATION.md#results-from-kaggle-version-2).

### 3.9 Information available at prediction

On unsmoothed maps the current event alone reached 26.47% accuracy and cumulative centering reached 26.06%. Complete run centering reached 77.80% (paired gain over the cumulative rule 51.73 percentage points, 95% participant interval 48.31 to 54.68). Removing drift added 3.21 points and enforcing counts added 3.88 points, reaching 84.88%. At the last position, where both centering rules use identical input maps, accuracy was 22.31% versus 75.75%. The contrast therefore reflects differences in training and scaling as well as access to future events. These [descriptive estimates](../docs/EVENT_CONTEXT.md) do not establish an upper bound for online decoding.

## 4 Discussion

The observed results show that conventional decoding with target run adaptation can perform well in this cohort. The narrower nested smoothing comparison exceeded the frozen hierarchy, but this changes representation as well as classifier. It does not identify smoothing alone as the cause of the difference. Matched comparisons did not resolve a hierarchy advantage, without proving equivalence or general architectural inferiority.

The primary 86.27% estimate requires a complete unlabeled run before prediction. The corresponding 89.29% estimate also uses known class counts. The personalized results above 90% require labeled calibration and schedule information. These figures answer different questions and should not be ranked as if they reflected the same deployment conditions.

The negative neural baselines document failures of those implementations and protocols. They do not establish that neural models generally fail or cannot benefit from the corrected representation. The full cohort also exposes participant heterogeneity, including two participants with unstable run level class topography in the exploratory audits.

The twelve condition analysis suggests that the recovered signal extends beyond the selected four labels within this cohort. The external task showed that maps could predict movements across sessions in the same people, but neither finer spatial detail nor count correction showed a clear advantage. A single correction cannot establish reliable preservation of correct predictions. Header alignment without motion correction may obscure fine patterns, and the frame change control cautions against attributing all information to neural responses. With only ten independent participants, the comparison cannot rule out modest effects.

### 4.1 Limitations

The primary preprocessing uses unlabeled test run data, including future events relative to any online decision. Balanced assignment additionally uses known class counts. The cohort has repeated observations but only 62 participants. Repeated nested validation does not correct every choice made during extensive exploration of the same cohort. QC60 is an exploratory sensitivity stratum. The original null ignored the mirrored acquisition structure; the completed replacement conditional test answers a narrower question and has finite resolution of `1/201`. Stability maps describe predictive feature consistency but do not establish anatomical causality. No exact four label external replication has been identified, and neither personalized candidate has been tested on an independent cohort.

### 4.2 Conclusion

The conditional test supports internal label information beyond the preserved schedule. Neither the performance of the two personalized models nor their ability to distinguish the two arm movements has been independently replicated. Direct confirmation requires a new cohort with those movements, labeled calibration runs and a compatible repetition schedule.

## Data And Code Availability

The primary data are [ds004044](https://doi.org/10.18112/openneuro.ds004044.v2.0.3). The auxiliary analyses use [ds000114](https://openneuro.org/datasets/ds000114) and [ds000224](https://doi.org/10.18112/openneuro.ds000224.v1.0.4). The [project repository](https://github.com/KazmirFahrier/fmri-motor-classification-thesis) provides code, aggregate results and an [artifact manifest](artifact_manifest.json). Large derived images are not included in Git.

## Author Contributions

`PENDING: CRediT roles for every author.`

## Funding

`PENDING: funding statement.`

## Declaration Of Competing Interests

`PENDING: author approved statement.`

## Acknowledgements

We thank the participants and investigators who made the datasets available, OpenNeuro for hosting the data, and Kaggle for computing resources. This data was obtained from the OpenNeuro database. Its accession number is ds000224.

## References

Gordon, E. M., Laumann, T. O., Gilmore, A. W., Newbold, D. J., Greene, D. J., Berg, J. J., Ortega, M., Hoyt-Drazen, C., Gratton, C., Sun, H., Hampton, J. M., Coalson, R. S., Nguyen, A. L., McDermott, K. B., Shimony, J. S., Snyder, A. Z., Schlaggar, B. L., Petersen, S. E., Nelson, S. M., & Dosenbach, N. U. F. (2017). Precision functional mapping of individual human brains. *Neuron, 95*(4), 791–807.e7. https://doi.org/10.1016/j.neuron.2017.07.011

Gorgolewski, K. J., Storkey, A., Bastin, M. E., Whittle, I. R., Wardlaw, J. M., & Pernet, C. R. (2013). A test-retest fMRI dataset for motor, language and spatial attention functions. *GigaScience, 2*, Article 6. https://doi.org/10.1186/2047-217X-2-6

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70. https://www.jstor.org/stable/4615733

Ma, S., Huang, T., Qu, Y., Chen, X., Zhang, Y., & Zhen, Z. (2022). An fMRI dataset for whole-body somatotopic mapping in humans. *Scientific Data, 9*, Article 515. https://doi.org/10.1038/s41597-022-01644-4

Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research, 11*, 1833–1863. https://www.jmlr.org/papers/v11/ojala10a.html

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

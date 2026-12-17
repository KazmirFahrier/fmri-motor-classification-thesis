# Run normalization improves offline motor decoding across participants and movement sequences in task fMRI

## Abstract

A decoder can classify each movement separately yet depend on the rest of the scan. We quantified the value of this context by subtracting the mean of unlabeled movement maps within each run. In 62 participants from OpenNeuro ds004044, a linear classifier achieved 26.06% accuracy using a running mean and 77.80% using the complete run. This exploratory comparison changes the training representation as well as access to future events. We therefore tested centering against uncentered maps in the Human Connectome Project S1200 release. We trained on one fixed movement sequence in 60 participants and tested on the opposite sequence in 40 unseen participants, then reversed directions. Five class accuracy increased from 75.25% to 83.25% (gain 8.00 percentage points; simultaneous 97.5% bootstrap interval 5.125 to 10.75). The gain was 7 points in one direction and 9 in the other. A spatial smoothing selector chose no smoothing in both directions. Run normalization thus improved offline decoding under two distinct task designs without supplying test labels or enforcing class counts. The external estimate applies to two fixed schedules that also differ in acquisition direction. It does not establish online performance or replicate the original distinction between forearm and upper arm movements.

Keywords: functional MRI; motor decoding; run normalization; test time adaptation; multivariate pattern analysis; validation

## Highlights

* A complete run provides an unlabeled reference for each movement map.
* Centering improved accuracy in both directions of an external schedule transfer test.
* The external classifier gained 64 correct decisions across 800 movement blocks.
* Spatial smoothing added no benefit under the prespecified selection rule.

## 1 Introduction

What information does a decoder need to recognize a movement in a new participant? A movement map contains both the response of interest and activity shared with other blocks in the same scan. A classifier trained on other people may have little information about that shared component. A completed run provides its own reference: subtracting the run mean expresses each map as a contrast with the other movements that participant performed.

This operation needs no target labels, but it changes the prediction problem. A decision about the first event uses measurements that arrive later. Moreover, if everyone follows the same task order, a decoder can predict labels from temporal position even when training and test participants never overlap. Participant separation addresses neither issue by itself. Small participant samples further limit the precision of validation estimates (Varoquaux, 2018).

Our contribution is to measure the gain from run normalization while making its information requirements explicit. We first compared progressively larger amounts of run context in a whole body mapping cohort. We then tested whether centering improved predictions in a distinct motor task when both participants and movement sequence changed. We evaluated spatial smoothing separately and applied the same classifier selection to nonimaging controls. We distinguish these tests from procedures that exploit known class counts, mirrored repetitions or labeled calibration runs.

## 2 Methods

### 2.1 Run normalization and its information requirements

For a run with $B$ movement maps, we transformed each map $x_{rb}$ in run $r$ and block $b$ as follows:

$$
z_{rb} = x_{rb} - \frac{1}{B}\sum_{j=1}^{B}x_{rj}.
$$

A spatial pattern added equally to all maps cancels exactly. The reference also contains the average movement response, so it depends on task composition. We applied the same rule separately to each training and test run. We never estimated a shared mean across training and test participants. Feature scaling across observations was fitted on training data only. The classifier made separate decisions, but its inputs shared the run reference. We call this offline adaptation. Even the uncentered external maps use a model fitted to the complete scan.

### 2.2 Discovery cohort

The primary cohort is OpenNeuro `ds004044` version `2.0.3` (Ma et al., 2022). The verified analysis set contains 62 participants, six runs per participant, 372 runs, and 2,976 four class events. Each complete run contains two events from each of four movement classes: left leg, right leg, forearm, and upper arm. The full task contains twelve movement conditions and is analyzed separately to test whether conclusions from the four class subset generalize across the broader somatotopic design.

All 62 participants define the primary cohort. Participants `sub-42` and `sub-52` define the QC60 sensitivity analysis following exploratory acquisition and response audits. This exclusion was fixed for subsequent comparisons, but was not selected independently of cohort exploration. Neither participant is removed from the primary estimate.

### 2.3 Event representation

Continuous event sequences were extracted at repetitions 3 through 10 after onset. The four class artifact contains 48 events per participant, eight temporal samples per event, and 13,824 spatial features per sample. Artifact validation confirmed all subjects, labels, run records, tensor shapes, and hashes before modeling.

The internal conventional representation averages the frozen response window after target run preprocessing. Native Gaussian smoothing is applied before spatial resampling. Feature standardization and classifier fitting use training participants only. Target run centering and linear event time detrending are exceptions: they estimate nuisance terms from the unlabeled events of each run separately at every lag, including held out runs.

### 2.4 Matched internal comparison of run context

In a separate descriptive comparison we fixed the unsmoothed grid at 24 voxels per axis and the linear SVM penalty at 0.0001. We used the same 30 participant splits and refit each representation. Each decision used either the current event map alone, the current map centered on all completed events including itself (first event unchanged), or the map centered on all eight events. We then added linear onset detrending and finally enforced two predictions per class using the same detrended scores. We averaged repeated decisions within participants and resampled 62 participants with replacement 20,000 times for marginal percentile intervals. All representations use previously denoised scans and known event windows ending ten TRs after onset. Restricting event context does not establish real time performance.

### 2.5 External test across movement sequences

We used minimally preprocessed motor task images from the 2017 Human Connectome Project (HCP) S1200 release (Van Essen et al., 2013; Barch et al., 2013; Glasser et al., 2013). We matched the official BALSA group of 100 unrelated participants to both motor runs in S1200. No images from the 2025 release entered this study. All participants passed checks of image geometry, finite values, motion records, timing and design rank. Each run contained two blocks each of left finger, right finger, left toe, right toe and tongue movement. LR and RL denote opposite phase encoding directions, not body sides.

Our [schedule audit](../docs/S1200_DESIGN.md) found that all participants shared one order per direction. Direction and position together therefore identify every movement. Shuffling labels separately within each run would destroy that structure, whereas exchanging intact schedules between people would leave it unchanged. We withheld the original confirmatory test. After inspecting timing but before scoring images, we froze a [separate transfer analysis](../docs/S1200_TRANSFER.md) in commit `e4d6e2f`. Only one of ten positions carries the same label in both directions. Training on one sequence and testing on the other challenges a position lookup but cannot separate sequence effects from acquisition direction.

We estimated each block with a separate least squares model. One regressor represented the target and another combined the remaining blocks. We convolved the block intervals with a normalized double gamma response (shapes 6 and 16, unit scale, relative weights 1 and negative one sixth, duration 32 seconds, 16 samples per 0.72 second repetition). Nuisance terms included six motion parameters, their first differences, an intercept and linear drift. We sampled every third voxel from index zero on each axis of the standard 2 mm grid, without estimating a mask from participants.

We permuted the sorted roster with NumPy default_rng (seed 20260824). The first 60 participants formed the development set and the remaining 40 the test set. We trained on LR and tested on RL, then trained on RL and tested on LR, keeping the same people in each partition. For each direction we used only the source run of development participants for selection and fitting. We refitted models rather than transferring weights from ds004044.

We compared raw maps, run centering, centering with linear block order detrending, and centering with Gaussian smoothing selected before testing. We applied smoothing in standard space before spatial sampling. Four participant folds in the development set selected the penalty of a class balanced linear support vector classifier (0.01, 0.1, 1 or 10) by pooled balanced accuracy. The smoothing condition jointly selected Gaussian standard deviation (0, 2, 2.8 or 4 mm), preferring less smoothing and then a smaller penalty on ties. Controls used position indicators, timing (position, onset and duration), or means and standard deviations of the six motion parameters during each block. For the secondary limb analysis we retained all ten blocks for normalization and omitted tongue from fitting and scoring.

We averaged each test participant's accuracy over directions, then averaged over participants. Accuracy equals balanced accuracy because the classes have equal counts. Primary differences were centering minus raw and selected smoothing minus centering. We resampled the 40 participants in pairs across methods and directions (20,000 draws, seed 20260824). We report marginal 95% percentile intervals and Bonferroni simultaneous 97.5% intervals for the two primary differences. Two sided tests compared absolute centered bootstrap differences with the absolute observed gain using a plus one correction and Holm adjustment (Holm, 1979). We required a positive simultaneous lower bound, adjusted p below 0.05 and positive gains in both directions. We did not test constant differences. These tests address gains conditional on fitted models and schedules, not accuracy against chance. Controls, detrending and the four class analysis are descriptive.

### 2.6 Prediction protocols

Independent prediction assigns each event label from its feature vector without enforcing test class counts. This is the primary internal benchmark.

Target run centering removes the run mean and linear event time detrending projects out the trend across events, separately at each lag. Both use the unlabeled collection of events from a test run. They are test run adaptation rather than fully inductive preprocessing. The independent decision rule alone does not make the pipeline valid for incomplete or online input.

Balanced assignment uses the known fact that a complete run contains exactly two events per class. It selects the maximum score assignment satisfying that composition. This is a design constrained transductive protocol and is secondary.

Repetition consistency additionally uses paired repetition structure within a complete run. Labeled five run calibration uses target participant labels and is reported separately as personalization.

### 2.7 Validation and model selection

The internal comparison uses six outer participant folds under each of five seeds (11, 23, 37, 51, 71), giving 30 evaluations, with four inner participant folds. The split construction groups by participant. Preprocessing candidates are selected using inner independent balanced accuracy only; SVM regularization is fixed. These repeated evaluations do not represent 30 independent cohorts. We audited stored summaries rather than refitting the benchmark.

The internal conventional classifier is a linear SVC evaluated through an exact precomputed linear kernel, with fixed `C=0.0001` and default uniform class weights. The nine candidate representations comprise native smoothing on `24^3` and `32^3` grids and unsmoothed `48^3`. Candidates are evaluated in fixed order, which also breaks selection ties. No additional candidate may be added after joint outcomes are visible. The candidate families themselves followed extensive cohort exploration; inner selection does not remove that research level adaptivity.

### 2.8 Comparators

Comparators include the historical pooled neural model, the historical subject wise neural holdout, a frozen mean window hierarchy, a nested temporal hierarchy, logistic regression, and preprocessing matched linear support vector machines. Comparisons between decoders use identical participant folds and representations whenever the scientific question concerns architecture.

### 2.9 Statistical analysis

For internal comparisons the unit of paired inference is participant mean balanced accuracy across repeated held out appearances. Confidence intervals use 20,000 paired participant bootstrap draws with seed `20260824`. The internal benchmark includes all 62 participants, with QC60 reported as sensitivity analysis.

An initial two draw software check used unrestricted within run shuffles. A September schedule audit verified that all 372 runs have condition sets and mirrored repetitions, which those shuffles break. The historical null is not treated as confirmatory. The completed amended 200 draw conditional null preserves set membership and jointly exchanges labels across mirrored repetitions. Every draw repeats inner preprocessing selection with fixed SVM settings. It tests the mean across six folds for seed 11, not the 30 fold headline statistic. Its null need not equal nominal chance. The dated amendment follows inspection of smoke outcomes and is not an original preregistration; see `docs/CONFIRMATION_AUDIT_2026-09-25.md`.

### 2.10 Exploratory personalization

We analyzed labeled personalization separately from subject independent prediction. D5 adapts the arm discrimination boundary using five labeled runs from the target participant. The frozen specialist reviews the least confident event in each complete run and changes it only when the corresponding mirrored repetition agrees with the unique missing class inferred from the other seven predictions. The joint candidate adds participant weighted regional evidence to the arm margin before updating confidence and applying that rule. The veto candidate instead retains D5 and blocks proposed arm swaps that disagree with regional evidence. Regional weights use validation within the five calibration runs. Only the sixth target run uses exclusively earlier calibration labels.

After discovery we reimplemented the final decision rules and compared joint with the frozen specialist and veto with D5. We resampled participants 50,000 times, keeping runs and seeds together. We report percentile accuracy intervals and Bonferroni adjusted intervals for the two gains. Exact paired sign flips used net correct counts per participant with Holm adjustment across the two comparisons. Inference assumes exchangeable paired outcomes under the null and independent participant clusters. Shared training folds and earlier selection on the same cohort limit these assumptions. The analysis conditions on fitted predictions and does not adjust for the full search history.

### 2.11 Auxiliary comparison across sessions

We tested two components on independent data from the Midnight Scan Club (Gordon et al., 2017; OpenNeuro ds000224). The five movements were left and right hand, left and right foot, and tongue. We fit a separate ridge classifier per participant using the first motor run of sessions 1 through 5. A schedule audit before scoring identified one missing and one imbalanced scan in session 6. We excluded that session for everyone and evaluated sessions 7 through 10 (10 participants, 400 test blocks). This tests neither a transferred classifier nor the original arm labels.

We sampled raw images on the first training grid using header transforms, standardized each scan over time, and removed the block mean and onset trend at each of eight lags spanning 6 to 20 seconds. We compared temporal mean maps with spatial cell averages, then tested a rule that changes only the least confident prediction when the other nine uniquely determine the remaining class under the known counts. We enumerated all 1,024 participant sign patterns for each paired difference, assuming symmetric differences under the null, and adjusted the two tests using Holm (1979). Percentile intervals resampled participants 50,000 times. See the [protocol and amendment](../docs/MSC_REPLICATION.md).

### 2.12 Ethics, data, and code

The study reuses deidentified datasets under their respective data use terms. No new human participants were recruited. Public source code, lightweight result records, split definitions, and reproduction commands are maintained in the project repository. We relied on the provider designation of unrelated participants and did not use restricted family records.

## 3 Results

### 3.1 Complete run context in the discovery cohort

On unsmoothed maps the current event alone reached 26.47% accuracy and cumulative centering reached 26.06%. Complete run centering reached 77.80% (paired gain over the cumulative rule 51.73 percentage points, 95% participant interval 48.31 to 54.68). Removing drift added 3.21 points and enforcing counts added 3.88 points, reaching 84.88%. At the last position, where both centering rules use identical input maps, accuracy was 22.31% versus 75.75%. The contrast therefore reflects differences in training and scaling as well as access to future events. These [descriptive estimates](../docs/EVENT_CONTEXT.md) do not establish an upper bound for online decoding.

### 3.2 Centering improved predictions across both HCP sequences

All 100 participants contributed both runs (2,000 blocks). Among the 40 held out participants, centering raised five class accuracy from 602 to 666 correct predictions across 800 blocks. It added 28 correct predictions when training on LR and 36 when training on RL. The mean gain of 8.00 percentage points met all three prespecified criteria (95% interval 5.50 to 10.375 points; simultaneous 97.5% interval 5.125 to 10.75; Holm adjusted p = 0.00010).

**Table 1. HCP S1200 accuracy by training and test direction.** Values are percentages. Each direction includes 400 test blocks. The interval resamples the same 40 people across directions.

| Input | LR to RL | RL to LR | Mean | 95% interval |
| :--- | ---: | ---: | ---: | :--- |
| Raw maps | 76.00 | 74.50 | 75.25 | 71.00 to 79.50 |
| Run centered | 83.00 | 83.50 | 83.25 | 79.38 to 87.00 |
| Centered and detrended | 84.50 | 83.25 | 83.88 | 80.13 to 87.50 |
| Smoothing selector | 83.00 | 83.50 | 83.25 | 79.38 to 87.00 |
| Position only | 10.00 | 10.00 | 10.00 | 10.00 to 10.00 |
| Timing only | 10.00 | 20.00 | 15.00 | 15.00 to 15.00 |
| Motion only | 19.75 | 21.25 | 20.50 | 18.13 to 22.88 |

The selector chose zero smoothing in both directions. Its predictions therefore provided no incremental gain and no variable paired difference to test. Detrending increased accuracy in one direction but slightly decreased it in the other. None of the three controls approached the imaging estimates.

In the [secondary limb analysis](../docs/S1200_RESULTS.md), centering increased accuracy from 77.19% to 84.84% (gain 7.66 points; 95% interval 5.16 to 10.00). Accuracy increased from 76.56% to 82.81% for LR to RL and from 77.81% to 86.88% for RL to LR. Both fits again selected zero smoothing.

### 3.3 Internal benchmarks under different information requirements

![Protocol separated performance](figures/protocol_separated_performance.png)

**Figure 1. Prediction protocol changes performance and interpretation.** Independent
subject decoding is separated from complete run design constrained decoding. Panel C
shows paired subject bootstrap intervals for nested native smoothing minus the frozen
temporal hierarchy. The independent intervals exclude zero, whereas the assignment
intervals do not. Panel C concerns the earlier smoothing comparison, not the joint
comparison. Bars combine historical holdout, fold mean and subject mean estimates
as identified in the benchmark table; they are not matched causal architecture
contrasts. Legacy holdout performance is not an all participant evaluation.

### 3.4 Historical high accuracy does not reproduce on the full cohort

The full cohort pooled legacy model ended at accuracy `0.2629` and balanced accuracy `0.2648`. The legacy subject wise holdout produced accuracy and balanced accuracy `0.2500`. These negative controls establish that the original `0.8522` subset result is not evidence of full cohort participant generalization.

### 3.5 A frozen hierarchy recovers signal, but not architectural superiority

The frozen nested temporal hierarchy reached independent accuracy `0.8314`. The design constrained complete run decoder reached balanced accuracy `0.8948`, and the conservative mean window hierarchy reached `0.8752`.

When the linear support vector machine received the same smoothing used by the hierarchy, the hierarchy advantage fell to `0.0040`, with a 95 percent interval from `-0.0119` to `0.0198`. This comparison does not establish superiority or equivalence; no equivalence margin was specified.

### 3.6 Internal smoothing and hierarchy comparison

Nested native Gaussian smoothing on the `24^3` representation reached independent balanced accuracy `0.8639` and design constrained balanced accuracy `0.8959`. Inner folds selected sigma `1.1` in 10 outer folds and sigma `1.4` in 20. The fixed best independent result was `0.8648`, so the observed cost of nested selection was less than `0.001`.

At participant level, nested smoothing improved over the frozen hierarchy by `0.0326`, with a 95 percent paired bootstrap interval from `0.0159` to `0.0497`. It improved 41 participants, tied one, and reduced performance for 20. The QC60 sensitivity difference was `0.0353`, with interval `0.0180` to `0.0527`.

### 3.7 Joint selection of spatial resolution and smoothing

Nested selection among `16^3`, `24^3`, `32^3`, and `48^3` unsmoothed grids selected `48^3` in all 30 outer folds and reached independent balanced accuracy `0.8447`. The recovered joint comparison reaches fold mean balanced accuracy `0.8627083333` independently and `0.8929482323` with assignment. Its subject means are `0.8631048387` and `0.8932795699`, respectively. All 62 subject entries are present for each rule. All three unsmoothed anchors reconstruct their published four decimal values. The six pilot folds agree exactly with the corresponding joint folds. The 24 voxel grid was selected in 17 folds and the 32 voxel grid in 13. These summary checks are not a fresh model reproduction.

### 3.8 Full task decoding and representational controls

Independent twelve condition decoding reached `0.6838` against nominal chance `0.0833` and a historical within run shuffled mean `0.0832`. A preprocessing matched smoothed result reached `0.7040`. These are descriptive internal results. The twelve condition and cross contrast permutation analyses also require an exchangeability audit before their null distributions support inferential claims; nominal chance alone does not address the acquisition schedule.

### 3.9 Design preserving conditional null

All 200 draws completed across six outer folds. Observed balanced accuracy was `0.8642045455`; the conditional null mean was `0.4075582386`, population standard deviation `0.0133238923`, and maximum `0.4351325758`. Zero draws reached the observed score, giving the plus one p value `(0 + 1)/(200 + 1) = 0.0049751244`. This is the finite Monte Carlo resolution, not a zero p value or evidence for a smaller reported p value. The observed fold scores and selected candidates exactly reconstruct the archived pilot; scores also match the six overlapping joint folds. Progress and final outputs agree, the event record digest matches the public schedule audit, and the retrieved script hash matches the frozen source. This supports within set label information beyond the preserved schedule under the amended conditional test. It does not replace the 30 fold estimate, erase cohort exploration, or demonstrate external generalization.

### 3.10 Personalized complete run analysis

The second implementation reproduced every final decision across 30 folds. Joint accuracy was 91.12% (95% interval 87.55% to 93.86%), a gain of 0.42 percentage points over the frozen specialist (adjusted interval 0.17 to 0.67; adjusted p = 0.000222). The veto reached 90.45% (86.87% to 93.22%), a gain of 1.53 points over D5 (adjusted interval 1.19 to 1.90; adjusted p < 0.001). The different references reflect accuracy and preservation objectives. Against D5, joint lost 30 correct decisions involving 16 distinct events in 12 participants. The veto corrected 228 decisions and lost none across the five seeds. These counts describe repeated decisions on 2,976 events, not independent samples. See the [personalized table](tables/personalized_validation.md).

Restricting scoring to run six, the joint gain over the specialist was 0.44 points (95% interval −0.08 to 1.01) and the veto gain over D5 was 1.57 points (0.93 to 2.26). The historical QC60 sensitivity estimates were 93.21% and 92.54%, respectively, without refitting. The [conditional schedule check](../docs/JOINT_VALIDATION.md) preserves mirrored positions and condition sets, but cannot isolate discrimination between the two arm classes. Neither candidate establishes population accuracy above 90% or guaranteed preservation.

### 3.11 Auxiliary comparisons in other motor tasks

No eligible independent cohort was verified for either personalized candidate. An [earlier comparison](../docs/REGIONAL_DETAIL.md) in ds000114 (Gorgolewski et al., 2013) involved finger, foot and lip movements in fixed order. Neither that task nor the Midnight Scan Club distinguishes forearm from upper arm.

In the Midnight Scan Club, mean maps correctly classified 250 of 400 blocks versus 243 for spatial averages (62.50% versus 60.75%). Maps corrected 38 errors and introduced 31. Five participants improved, three declined and two tied. The paired gain was 1.75 percentage points (95% bootstrap interval −1.25 to 4.75; Holm adjusted p = 0.719). Count correction changed one error to a correct prediction (62.75%; gain 0.25 points, interval 0 to 0.75; adjusted p = 1). The full sequence reached 60.00%, frame change alone 27.50% and position alone 22.25%, against nominal chance of 20%. [Table of estimates and intervals](../docs/MSC_REPLICATION.md#results-from-kaggle-version-2).

## 4 Discussion

Subtracting the mean movement map of a completed run improved decoding in unseen participants even when the test sequence differed from the training sequence. The most informative evidence is the eight point gain in HCP, not the largest accuracy in the discovery cohort. In HCP, both classifiers started from the same block estimates and had access to the same completed scans. The comparison therefore tests the value of expressing each movement relative to its run, rather than the value of waiting for the scan to finish.

The much larger internal contrast answers a different question. Progressive centering changes the reference after every event. Complete centering uses a single reference throughout. Even at the last event, where the input maps agree, performance differed markedly. This points to the importance of matching the training representation and scaling to the intended use. The two cohort estimates should not be pooled or interpreted as estimates of the same effect.

The result is consistent with removing a shared run component, but it does not identify its origin. A common component could include physiology, scanner variation or activity shared across movements. The motion and timing controls test particular predictors, not all routes by which nuisance information could enter the images. Unbalanced movement frequencies could also shift the reference itself. A prospective test with independently varied schedules and movement counts would address that limitation.

Spatial smoothing showed a different pattern. Although the internal search favored smoothed maps, the external selector retained unsmoothed maps throughout. This is evidence against assuming an additional benefit from the selection procedure, not proof that every nonzero width is ineffective. The cohorts also differed in task, image sampling and response estimation.

The internal 86.27% estimate requires a complete unlabeled run before prediction. The corresponding 89.29% estimate also uses known class counts. The personalized results above 90% require labeled calibration and schedule information. These figures answer different questions and should not be ranked as if they reflected the same deployment conditions.

The negative neural baselines document failures of those implementations and protocols. They do not establish that neural models generally fail or cannot benefit from the corrected representation. The full cohort also exposes participant heterogeneity, including two participants with unstable run level class topography in the exploratory audits.

The twelve condition analysis suggests that the recovered signal extends beyond the selected four labels within this cohort. The Midnight Scan Club comparison showed that maps could predict movements across sessions in the same people, but neither finer spatial detail nor count correction showed a clear advantage. A single correction cannot establish reliable preservation of correct predictions. Header alignment without motion correction may obscure fine patterns, and the frame change control cautions against attributing all information to neural responses. With only ten independent participants, the comparison cannot rule out modest effects.

### 4.1 Limitations

Both cohorts use unlabeled test run data, including future events relative to any online decision. Balanced assignment additionally uses known class counts. The discovery cohort has repeated observations but only 62 participants. Repeated nested validation does not correct every choice made during extensive exploration of the same cohort. QC60 is an exploratory sensitivity stratum. The original null ignored the mirrored acquisition structure; the completed replacement conditional test answers a narrower question and has finite resolution of `1/201`. Stability maps describe predictive feature consistency but do not establish anatomical causality. No exact four label external replication has been identified, and neither personalized candidate has been tested on an independent cohort.

The HCP test used a single development split and two fixed schedules. Its intervals reflect variation among test participants, not uncertainty from retraining, selecting another cohort or drawing new sequences. Movement order, scan direction and session effects remain linked. This conditional transfer result does not satisfy the original HCP task randomization criterion. The 2025 release was not analyzed and would not constitute independent evidence if participants overlap.

### 4.2 Conclusion

For offline motor decoding, the mean of a participant's unlabeled movement maps provides a useful within run reference. Centering improved accuracy in both directions of a test across participants and movement sequences. Selecting spatial smoothing added no further gain. These findings support reporting the test information available to a decoder alongside its accuracy. They do not establish online performance or external validation of personalized arm discrimination.

## Data And Code Availability

The primary data are [ds004044](https://doi.org/10.18112/openneuro.ds004044.v2.0.3). The auxiliary analyses use [ds000114](https://openneuro.org/datasets/ds000114) and [ds000224](https://doi.org/10.18112/openneuro.ds000224.v1.0.4). HCP S1200 motor data are available under [HCP access terms](https://www.humanconnectome.org/study/hcp-young-adult/data-releases). The [project repository](https://github.com/KazmirFahrier/fmri-motor-classification-thesis) provides code, aggregate results and an [artifact manifest](artifact_manifest.json). See [reproduction instructions](../docs/CURRENT_STATUS.md) and [aggregate transfer results](../docs/S1200_RESULTS.md). HCP images, identifiers and individual predictions are not redistributed.

## Author Contributions

`PENDING: CRediT roles for every author.`

## Funding

`PENDING: funding statement.`

## Declaration Of Competing Interests

`PENDING: author approved statement.`

## Acknowledgements

We thank the participants and investigators who made the datasets available, OpenNeuro for hosting the data, and Kaggle for computing resources. This data was obtained from the OpenNeuro database. Its accession number is ds000224.

Data were provided in part by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington University.

## References

Barch, D. M., et al. (2013). Function in the human connectome: Task-fMRI and individual differences in behavior. *NeuroImage, 80*, 169–189. https://doi.org/10.1016/j.neuroimage.2013.05.033

Glasser, M. F., et al. (2013). The minimal preprocessing pipelines for the Human Connectome Project. *NeuroImage, 80*, 105–124. https://doi.org/10.1016/j.neuroimage.2013.04.127

Gordon, E. M., Laumann, T. O., Gilmore, A. W., Newbold, D. J., Greene, D. J., Berg, J. J., Ortega, M., Hoyt-Drazen, C., Gratton, C., Sun, H., Hampton, J. M., Coalson, R. S., Nguyen, A. L., McDermott, K. B., Shimony, J. S., Snyder, A. Z., Schlaggar, B. L., Petersen, S. E., Nelson, S. M., & Dosenbach, N. U. F. (2017). Precision functional mapping of individual human brains. *Neuron, 95*(4), 791–807.e7. https://doi.org/10.1016/j.neuron.2017.07.011

Gorgolewski, K. J., Storkey, A., Bastin, M. E., Whittle, I. R., Wardlaw, J. M., & Pernet, C. R. (2013). A test-retest fMRI dataset for motor, language and spatial attention functions. *GigaScience, 2*, Article 6. https://doi.org/10.1186/2047-217X-2-6

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70. https://www.jstor.org/stable/4615733

Ma, S., Huang, T., Qu, Y., Chen, X., Zhang, Y., & Zhen, Z. (2022). An fMRI dataset for whole-body somatotopic mapping in humans. *Scientific Data, 9*, Article 515. https://doi.org/10.1038/s41597-022-01644-4

Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research, 11*, 1833–1863. https://www.jmlr.org/papers/v11/ojala10a.html

Van Essen, D. C., et al. (2013). The WU-Minn Human Connectome Project: An overview. *NeuroImage, 80*, 62–79. https://doi.org/10.1016/j.neuroimage.2013.05.041

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

# What does run centering remove?

## Results verified 25 December 2026

Kaggle v1 completed. The [aggregate output](../findings_2026-08-18_interpretation/experiments/run_variance.results.json) reproduced all five archived raw and full seed accuracies. SHA256: `ab365326d89554534ba2a528107f9b2097a5b81dbb5ae88fdadad0c9a63ea6ed`.

**Original release only.** The [event order issue](KNOWN_ISSUES.md) identified after submission affects two of 62 participants. These estimates describe the archived 2,976 maps, not corrected labels or HCP. Reextract the affected windows before repeating the analysis. The condition sets also limit movement specificity.

| Source | Share of total squared variation |
| :--- | ---: |
| Participant mean | 98.5854% |
| Run departure within participant | 1.1576% |
| Movement mean | 0.0022% |
| Participant by movement | 0.0370% |
| Run by movement within participant | 0.0736% |
| Repetition residual | 0.1442% |

Run centering removed the first two terms, leaving 0.2571% of the original squared variation. This does not mean 99.74% was noise. A participant mean can reflect several stable influences; these maps cannot identify their biological or technical origins.

| Control | Accuracy | Arm events, four class accuracy |
| :--- | ---: | ---: |
| Raw | 26.47% | 26.99% |
| Subtract participant mean only | 59.45% | 58.17% |
| Subtract run departure only | 25.83% | 27.26% |
| Translate test maps only | 32.10% | 38.40% |
| Refit centered, raw scales | 32.80% | 14.41% |
| Refit centered, centered scales | 77.80% | 76.32% |

Participant subtraction gained 32.98 points. Removing run departures then added 18.35 points, versus a loss of 0.64 alone. The interaction was 18.99 points (95% participant interval 16.24 to 21.81). The two effects cannot be treated as independent.

Along the second path, test translation added 5.63 points (4.50 to 6.84), refitting added 0.70 (negative 0.95 to 2.41), and estimating training voxel scales after centering added 45.00 (41.73 to 47.97). Total gain over raw was 51.33 (47.98 to 54.34), not the comparison against cumulative centering. The small average refit change conceals a 23.99 point decline on arm events.

The largest step changed the scaling of already centered maps. At fixed SVC C this changes both relative voxel weights and effective regularization. Compare a single global scale matched to training feature energy against voxel specific scaling before attributing this gain to spatial reweighting. Intervals are descriptive and conditional on the fitted models.

## Frozen protocol

Private Kaggle job `thesis-run-variance` v1, submitted 21 December 2026 at 22:12 UTC from commit `e3113cd`. Retrieved script SHA256 matched the staged source: `be2864f5d74507b562ea199763732ab04a835595ee0eef5c400cf3c67938fbe5`. Once aggregate results are available, verify with `python3 scripts/check_run_variance.py`.

Locked before execution, 21 December 2026. Exploratory ds004044 analysis, not a new replication or an HCP mechanism estimate. No tuning or selection.

Reuse [event context](EVENT_CONTEXT.md) maps, seeds, participant folds and linear SVC. Require raw and centered participant accuracies within 0.0002 of 0.2647 and 0.7780. No detrending, smoothing or quota assignment.

Partition total squared deviations from the grand voxel means into six orthogonal terms in the balanced design. Report degrees of freedom, energy fractions and energy per degree. This is observed variation, not latent variance components. Labels define descriptive cells only. Verify closure and the exact removed energy. With two repetitions per movement in each run, subtracting a common map preserves all within run differences and movement contrasts. A large removed fraction need not imply a large predictive gain.

Compare raw, subtract participant mean only, subtract run departure from participant mean only, and full run subtraction. Both partial controls need six unlabeled runs per person and are diagnostic only. Report both orders of subtraction and interaction. Then hold the raw classifier and voxel scales fixed and translate each test run to the training grand mean. Next refit on centered maps with raw training scales. Finally refit with centered training scales. These sequential contrasts isolate translation, refitting and scale changes along one path, not unique causal contributions. Fixed C means rescaling can change effective regularization.

Report mean correctness over seeds and events per person, arm subset, seed estimates, paired changes and descriptive percentile intervals from 20,000 participant resamples with fixed fits. No independent seed inference. No claim about motion, anatomy, physiology or scanner causes.

Stage with `python3 scripts/stage_run_variance.py /path/to/new/private_folder`, then `kaggle kernels push -p /path/to/new/private_folder` using the authorized archive owner. Publish aggregate JSON only.

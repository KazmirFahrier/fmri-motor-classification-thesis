# What does run centering remove?

Private Kaggle job `thesis-run-variance` v1, submitted 21 December 2026 at 22:12 UTC from commit `e3113cd`. Retrieved script SHA256 matched the staged source: `be2864f5d74507b562ea199763732ab04a835595ee0eef5c400cf3c67938fbe5`. Once aggregate results are available, verify with `python3 scripts/check_run_variance.py`.

Locked before execution, 21 December 2026. Exploratory ds004044 analysis, not a new replication or an HCP mechanism estimate. No tuning or selection.

Reuse [event context](EVENT_CONTEXT.md) maps, seeds, participant folds and linear SVC. Require raw and centered participant accuracies within 0.0002 of 0.2647 and 0.7780. No detrending, smoothing or quota assignment.

Partition total squared deviations from the grand voxel means into six orthogonal terms in the balanced design. Report degrees of freedom, energy fractions and energy per degree. This is observed variation, not latent variance components. Labels define descriptive cells only. Verify closure and the exact removed energy. With two repetitions per movement in each run, subtracting a common map preserves all within run differences and movement contrasts. A large removed fraction need not imply a large predictive gain.

Compare raw, subtract participant mean only, subtract run departure from participant mean only, and full run subtraction. Both partial controls need six unlabeled runs per person and are diagnostic only. Report both orders of subtraction and interaction. Then hold the raw classifier and voxel scales fixed and translate each test run to the training grand mean. Next refit on centered maps with raw training scales. Finally refit with centered training scales. These sequential contrasts isolate translation, refitting and scale changes along one path, not unique causal contributions. Fixed C means rescaling can change effective regularization.

Report mean correctness over seeds and events per person, arm subset, seed estimates, paired changes and descriptive percentile intervals from 20,000 participant resamples with fixed fits. No independent seed inference. No claim about motion, anatomy, physiology or scanner causes.

Stage with `python3 scripts/stage_run_variance.py /path/to/new/private_folder`, then `kaggle kernels push -p /path/to/new/private_folder` using the authorized archive owner. Publish aggregate JSON only.

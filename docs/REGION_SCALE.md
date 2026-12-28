# Where does voxel scaling help?

28 December 2026 UTC. [Private Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-region-scaling) version 2 running. Results pending. Exploratory analysis of ds004044, not an external replication or a new benchmark.

Version 1 verified 12 corrected source scans but failed the atlas fetch and checksum assertion before fitting. The log contains no regional estimates. Version 2 packages both archived TemplateFlow references in the private staging script, verifies their original SHA256 digests before submission and again on Kaggle, and leaves the regional analysis unchanged.

## Question

Does the [arm discrimination gain](MOVEMENT_PAIRS.md) depend on changing the relative weights of features in a particular anatomical region? Primary outcome: direct forearm versus upper arm accuracy. Compare with left versus right leg, four class accuracy and individual recalls. Binary tasks assume known movement family.

## Design

Reuse corrected events, complete run centering, 62 participants, five seeds and six subject folds per seed. Keep the existing 24 cubed feature coordinates, not a new template resampling of the data. For each participant invert the stored template to native registration from the regional removal study. Require brain Dice at least 0.70, consistent physical grids across six runs within 0.1 mm and nonempty masks. Sample Harvard Oxford cortical labels at the feature centers with nearest neighbor interpolation. Report minimum, mean and maximum feature counts across people.

* Motor: precentral and supplementary motor regions (7, 26).
* Sensory: postcentral (17).
* Visual comparison: prior occipital grouping (22, 23, 24, 32, 36, 47, 48).
* Outside: unlabeled grid points outside the template brain, a nuisance proxy.
* Remaining: every other feature including unlabeled interior.

Compare raw training voxel scales (fixed) with centered training scales (voxel). Match total training energy before mixing these representations, so a global multiplier alone cannot create regional differences. Refit linear SVMs with inverse mean training kernel diagonal as C for each task and configuration. No tuning. Require the six previous class and binary metrics for both endpoints across five seeds to match within 1e-10.

For each region report the gain when only that region changes from fixed to voxel, and the loss when only that region reverts from voxel to fixed. Positive values on both support a contribution in both contexts. Features are not removed in these comparisons. Also compare both scaling choices with outside features masked out, and using only outside features. Use 20000 paired participant bootstrap draws after averaging repeats. Intervals are descriptive, not adjusted for multiple comparisons.

## Limits

These effects need not add up. Region sizes differ and changing the weights can change the fitted boundary elsewhere. Individual masks are approximate and coarse features mix tissues. Visual prediction cannot separate cue processing from other task responses. Outside prediction can reflect global standardization, interpolation, registration or motion and is not a direct physiological measurement. A null outside effect cannot rule out nuisance within the brain.

## Replay

Run `python3 scripts/stage_region_scale.py /private/new_folder /private/reference_folder` then `kaggle kernels push -p /private/new_folder` with authorized access. Supply the original MNI152NLin6Asym files named `res-02_atlas-HOCPA_desc-th25_dseg.nii.gz` and `res-02_desc-brain_T1w.nii.gz`. The [builder](../scripts/stage_region_scale.py) combines the prior scaling loader with the [regional experiment](../scripts/region_scale.py). Version 2 script SHA256: `05512125f95d5e9d69b2bfb915bf8537c4ed63c235390381802e3cf23b977e27`. Keep registration inputs and logs private. Verify 30 fits and reference scores before interpreting aggregate region_scale.json.

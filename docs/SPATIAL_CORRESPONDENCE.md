# Functional spatial correspondence

[Private Kaggle run](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-spatial-correspondence).
Exploratory error analysis on the existing cohort. No new model selection.
The primary question is whether weaker correspondence of sensorimotor
forearm versus upper arm patterns predicts more persistent swaps on separate
runs. All 62 participants are retained, including people with zero errors.

## Results

[Kaggle statistics](../findings_2026-08-18_interpretation/experiments/spatial_correspondence.results.json).
All 62 people and 139 persistent errors were recovered. Rank correlation
of person level mismatch across the two halves was 0.510, but median
within person run pattern correlation was just 0.239.

| Predictor | Outcome on separate runs | Mean rho | 95% interval |
| --- | --- | ---: | ---: |
| Arm sensorimotor mismatch | All swaps | 0.091 | -0.111 to 0.291 |
| Arm centroid distance | All swaps | 0.075 | -0.109 to 0.249 |
| Arm sensorimotor mismatch | Upper arm swaps | -0.094 | -0.288 to 0.104 |
| Arm sensorimotor mismatch | Forearm swaps | 0.245 | 0.068 to 0.417 |
| Visual arm mismatch | All swaps | 0.082 | -0.130 to 0.289 |
| Sensorimotor leg mismatch | All swaps | 0.165 | -0.055 to 0.368 |

The adjusted estimate was 0.113 extra swaps per standard deviation of
mismatch (interval -0.166 to 0.394, 12 arm events). Forearm results varied
between 0.071 and 0.420. Mismatch was weakly related to alignment benefit
(rho 0.090). Median contrast centroid distance of 16.18 mm incorporates
noise and registration uncertainty and is not anatomical displacement.
No strong overall association supports using these spatial metrics for
participant exclusion or as the main explanation of upper arm errors.

## Protocol

Verify archived predictions for 30 splits, five repeated seeds and the 139
arm events called the opposite arm class in all seeds. Reuse the archived
32 cubed feature grid at native smoothing sigma 1.4 for all participants.
Center and detrend within each run, then average eight lags. Difference the
two class means in each run. Use the archived affine transforms and native
T1w denoised headers to sample these contrasts on every second selected
atlas voxel in TemplateFlow MNI152NLin6Asym space. Require common field
of view for comparisons. Use Harvard Oxford cortical labels 7,17,26 for
sensorimotor and 22,23,24,32,36,47,48 for visual. Leg contrast in
sensorimotor cortex and arm contrast in visual cortex are specificity checks.

For each person average odd runs and compare against the other 61 people
on odd runs. Count persistent arm swaps on even runs. Reverse the roles
and average the two participant Spearman correlations. Mismatch is one
minus spatial Pearson correlation. Secondary location measure is the mean
Euclidean distance between the person's and reference's centroids of the
top and bottom tenths of contrast in each hemisphere separately. This
describes distributed preferences, not single activation peaks.

Check repeatability as mean pairwise correlation between the three source
run contrasts. Adjusted slopes use target error count per standard deviation
of source mismatch controlling for repeatability, contrast spatial standard
deviation and registration Dice. Participant bootstrap intervals use 10,000
paired draws, seed 20261213, conditional on fixed references and fits.
Exploratory controls and subgroups have no multiplicity adjustment.
The gain outcome is change in arm accuracy from archived five run labeled
alignment versus frozen. It shares calibration data with source maps.
A relationship with participant error burden cannot identify the cause of
an individual error or establish anatomical causation. Coarse features and
residual registration error limit spatial interpretation.

## Directional diagnostic

[Kaggle follow up](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-directional-check)
and [statistics](../findings_2026-08-18_interpretation/experiments/directional_check.results.json).
Post hoc, with identical split conventions. Average the frozen four class
forearm score minus upper arm score across seeds. In balanced true arm
events, the mean is the model's preference and the difference of class
means is separation. Target direction is persistent upper arm errors
minus forearm errors. Labels enter this diagnostic. Scores are not probabilities.

Separation correlated with fewer persistent swaps on separate runs
(rho -0.496, interval -0.653 to -0.299). Preference tracked target
direction (0.485, 0.280 to 0.648). Absolute preference tracked total
swaps (0.329) but showed little association with spatial mismatch
(0.041) or benefit of alignment (0.067). Shared classifiers and the
same cohort limit interpretation. These results describe model behavior,
not neural mechanisms. Compare offset correction alone with rotation
under identical calibration budgets before claiming a remedy.

## Replay

Package with `python3 scripts/build_spatial_correspondence.py` and push
the generated spatial_correspondence folder under the interpretation
Kaggle directory. Use Kaggle only for computation. Check correspondence.json
and the three participant summaries on completion.
Then package with `python3 scripts/build_directional_diagnostic.py` and
push the directional_check folder on Kaggle.

# Single trial block estimation

2026-12-14. Exploratory [private Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-trial-glm).
[Analysis source](../findings_2026-08-18_interpretation/kaggle/trial_glm/trial.py).
Use the four archived inputs in the metadata. Submit with
`kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/trial_glm`.

## Protocol

Use all six scans per person. Reconstruct volumes 8 through 231 from
overlapping onset sequences on the 24 cubed grid, requiring identical
overlaps and complete coverage. The opening rest block is unavailable.
Volumes are already spatially standardized, not raw signal intensities.

Fit ordinary least squares jointly for 24 distinct movement blocks per
scan plus intercept and linear trend. Convolve each 16 second boxcar
with a fixed gamma shape 6 minus shape 16 divided by six, unit scales,
normalized to unit sum. Sample every two seconds. No class identity goes
into the design. This requires known onsets and the full scan, not online
inference. No temporal whitening or additional motion regressors are used.

Select the eight benchmark events and compare block coefficients with
the 6 through 20 second window mean. Both representations use scan
centering and linear event detrending. Compare without extra smoothing
and with a fixed Gaussian sigma 0.65 grid voxels applied after extraction.
This is not the native smoothing in the prior nested benchmark.
The primary comparison is GLM versus window without extra smoothing.

Use identical training participant standardization and linear SVM
(C 0.0001) over 30 frozen folds. A secondary blend averages four class
decision scores with 75 percent frozen and 25 percent smoothed GLM weight.
No target participant labels or balanced assignment. Average five seeds
per participant before 20000 participant bootstrap draws, seed 20261214.
Intervals are pointwise, conditional on fitted models. In the JSON, gains
compare to the named reference; persistent counts always use the original
frozen predictions. The control check uses unweighted mean fold accuracy;
tables use pooled events with equal counts per participant.

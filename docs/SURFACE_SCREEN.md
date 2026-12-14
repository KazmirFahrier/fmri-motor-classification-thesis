# Approximate cortical surface screen

2026-12-14. [Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-surface)
and [source](../findings_2026-08-18_interpretation/kaggle/surface_screen/surface.py).
This screen does not reconstruct surfaces from raw T1 images. It uses
the existing ds004044 CIFTify midthickness meshes and MSMSulc spheres.
No movement contrast maps are classifier inputs.

## Results

Version 1 completed 62 participants, 372 runs and 30 folds.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/surface_screen.results.json).
All sampled coordinates were inside the grid. Minimum whole brain affine
Dice was 0.720. The surface motor mask contained 2296 to 2325 vertices
per fold versus 2149 motor grid points. Neither check proves local alignment.

| Method | Overall % | Arms % | Forearm recall % | Upper arm recall % |
| --- | ---: | ---: | ---: | ---: |
| Original volume | 86.24 | 82.04 | 84.78 | 79.30 |
| Affine cortical grid | 87.28 | 81.21 | 83.39 | 79.03 |
| Approximate surface | 86.40 | 80.01 | 82.82 | 77.20 |
| Motor grid | 84.61 | 75.46 | 79.27 | 71.64 |
| Motor surface | 83.73 | 74.76 | 77.82 | 71.69 |
| Frozen benchmark | 86.31 | 82.49 | 85.51 | 79.46 |
| Frozen plus surface | 86.34 | 82.57 | 85.62 | 79.52 |

Surface minus affine cortical grid was −0.89 percentage points overall
(95% interval −1.83 to 0.03) and −1.20 points for arms (−2.82 to 0.42).
Surface minus original volume was +0.16 points overall (−1.59 to 1.85).
The surface model corrected 23 of 139 persistent swaps in all five fits
but lost 70 previously always correct events across classes. The blend
corrected none consistently and gained 0.03 points overall versus frozen
(−0.03 to 0.10). Keep the frozen decoder. These data do not test projection
of full resolution functional volumes using an exact nonlinear transform.

## Protocol

Sample each hemisphere at 8192 fixed Fibonacci sphere directions using
the nearest registered vertex. Verify matching topology, hemisphere,
finite coordinates and volume bounds. The mesh has native topology but
standard space coordinates. Apply the previous atlas to T1 affine and
the first run image header to approximate positions on the archived
32 cubed grid. This is not the original nonlinear inverse warp. Mesh
coverage measures bounds, not anatomical accuracy. No medial wall mask
or ribbon integration is applied. Sampling cannot restore fine structure
already lost to smoothing or resizing.

Use identical event patterns for all comparisons: native smoothing
sigma 1.4 voxels, mean at 6 through 20 seconds, remove scan intercept and
linear event trend. Compare the original grid, an affine volume control
on the 4 mm Harvard Oxford cortical grid and the surface samples.
The primary contrast is surface versus affine cortical volume overall.
Secondary comparisons restrict to atlas labels 7, 17 and 26. For the
surface mask, use only training participants' mean vertex positions.
Atlas sampling and coverage differ, so this is not a pure geometry test.

Use 30 frozen participant splits, training standardization and linear
SVM with C equal to 0.0001 times 32768 divided by feature count.
Separately average frozen and surface decision scores at fixed weights
0.75 and 0.25. No target labels or balanced assignment. Average seeds
within each participant then bootstrap people 20000 times, seed 20261214.
Intervals are pointwise, conditional on the learned models. Fixed and lost
counts are consistent changes across all fits relative to frozen predictions.

Run with authorized private inputs and internet access for public anatomy:

```sh
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/surface_screen
```

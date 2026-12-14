# Approximate cortical surface screen

2026-12-14. [Kaggle experiment](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-surface)
and [source](../findings_2026-08-18_interpretation/kaggle/surface_screen/surface.py).
This screen does not reconstruct surfaces from raw T1 images. It uses
the existing ds004044 CIFTify midthickness meshes and MSMSulc spheres.
No movement contrast maps are classifier inputs.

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

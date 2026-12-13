# Fine scale motor patterns

Exploratory follow up to [regional patterns](MOTOR_REGIONS.md).
Status: extraction in progress. The outcome is a diagnostic of the
selected scans, not generalization accuracy. No decoder tuning.

## Protocol

[Extract](../findings_2026-08-18_interpretation/kaggle/fine_motor/extract/extract.py)
the 62 raw scans from OpenNeuro ds004044 on Kaggle. Verify each SHA256
against the archived motion and registration inputs. Sample at native
2 mm spacing with linear rigid motion correction. Remove intercept,
linear drift and six motion terms. Standardize over time with a scale
floor of one and average TRs 3 through 10 relative to onset. Native
means no extra smoothing, not absence of interpolation. Map Harvard
Oxford labels 7, 17 and 26 into each scan and pool their voxels.

[Compare](../findings_2026-08-18_interpretation/kaggle/fine_motor/compare/compare.py)
native maps with three paired variants: mask normalized Gaussian smoothing
(sigma 2.5 mm), sampling every other voxel (4 mm), and both. This isolates
two operations, not the entire original preprocessing pipeline.

1. Compare spatial correlation to the same versus opposite movement in
   the other half of the mirrored schedule. Positive margin favors the
   instructed movement. References require labels and share the scan.
2. Repeat in 6 mm radius searchlights. Use identical centers with at least
   ten coarse voxels and report mean margin and fraction positive. No
   selection of high scoring neighborhoods.
3. Locate the center of positive response above the 90th percentile,
   weighted by excess. Compare distance to the same and opposite movement
   centers in atlas mm. A pooled center need not be an active voxel.
4. Measure correlation between forearm minus upper arm maps in the two
   schedule halves. Count each scan once. Repeated scans from a person
   are averaged before the cohort estimate.

The target is 26 persistent errors with unfavorable personal evidence
and an always correct mirror. Other discordant pairs number 41. The 36
control pairs use the earlier correct event as query. Order, movement
and participants are not fully matched between groups. Bootstrap people
jointly 20000 times, seed 20261213. Arrays are mean and pointwise 95%
percentile limits, not simultaneous intervals. Counts are unweighted.
Selection on previous errors makes all comparisons conditional.

## Reproduction

Use the private motion JSON files from [the matched audit](MATCHED_ARM_PAIRS.md),
the aligned maps and atlas from the regional audit and the private selective
audit. From the repository root, push each directory with its metadata:

```sh
base=findings_2026-08-18_interpretation/kaggle/fine_motor
kaggle kernels push -p "$base/extract"
# Wait for all 62 maps before submitting the comparison.
kaggle kernels push -p "$base/compare"
```

Do not publish individual maps, motion traces or event tables.

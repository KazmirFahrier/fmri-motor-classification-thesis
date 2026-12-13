# Fine scale motor patterns

Exploratory follow up to [regional patterns](MOTOR_REGIONS.md).
Status: [extraction](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-fine-motor-maps)
and [comparison](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-fine-motor-comparison)
both completed on Kaggle, version 1. The outcome is a diagnostic of the
selected scans, not generalization accuracy. No decoder tuning.

## Findings

[Aggregate results](../findings_2026-08-18_interpretation/experiments/fine_motor.results.json).
All 62 scans passed source verification. There were 40 participants,
including 22 contributing the 26 target pairs. The first three columns
of results concern the targets. The last uses all selected scans.

| Variant | Correct template matches | Local margin | Center displacement mm | Contrast correlation |
| --- | ---: | ---: | ---: | ---: |
| Native 2 mm | 12/26 | 0.022 | 10.94 | −0.009 |
| Smoothed 2 mm | 14/26 | 0.085 | 10.04 | 0.103 |
| Unsmooth 4 mm | 12/26 | 0.023 | 11.91 | −0.014 |
| Smoothed 4 mm | 14/26 | 0.086 | 10.11 | 0.105 |

Smoothing at 2 mm increased contrast correlation by 0.113 (pointwise
95% interval 0.046 to 0.183). Native minus coarse without smoothing
was 0.005 (−0.004 to 0.015). This supports repeatability in these scans,
not a gain in independent decoding or evidence that every preprocessing
operation preserves information.

Native minus smoothed participant weighted template matching differed by
−6.8 percentage points (−27.3 to 13.6). Native matching also identified
only 17 of 36 control queries. A match is not a recovered classifier error.
The local margin difference was −0.062 (−0.176 to 0.045) across 1092 to
1770 overlapping neighborhoods per scan. This average cannot rule out a
small informative patch. Native displacement exceeded control displacement
by 1.09 mm (−2.83 to 5.78). With smoothing, target centers were 5.61 mm
closer to their own movement than to the other movement (1.49 to 10.13),
but the change from native was uncertain. A fixed second scan reference
would be a stronger check than another search on these selected pairs.
Keep the frozen preprocessing and classifier unchanged.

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

# Matched arm repetitions

Exploratory, 2026-12-12. Follow up to [first run audit](FIRST_RUN_AUDIT.md).
The frozen independent decoder called one occurrence the opposite arm class
in all five seeds and the other occurrence correctly in all five seeds.
There are 67 such pairs in 62 motor runs from 40 participants. The same
runs contain 36 other arm pairs with both occurrences always correct.
Those comparison pairs are selected by run and often differ in movement.
The sampling does not estimate the population effect of starting a session.

## Results

[Aggregate measurements and checksums](../findings_2026-08-18_interpretation/experiments/matched_arm_pairs.aggregate.json)

All 62 scans passed. Synthetic maximum absolute component errors were
0.061 mm or less and below 0.0025 radians. Median within scan correlation
between displacement and raw frame changes was 0.754.

| Participant weighted measure | Error | Correct | Difference (95% interval) |
| --- | ---: | ---: | ---: |
| Movement displacement, mm | 0.221 | 0.226 | -0.005 (-0.034 to 0.023) |
| Delayed displacement, mm | 0.212 | 0.237 | -0.025 (-0.053 to 0.002) |
| Raw frame changes, percent | 2.797 | 2.964 | -0.167 (-0.296 to -0.041) |
| Pattern strength | 0.457 | 0.430 | 0.027 (0.001 to 0.051) |
| Within event coherence | 0.217 | 0.118 | 0.098 (0.046 to 0.154) |
| Opposite arm similarity | 0.049 | 0.007 | 0.042 (-0.010 to 0.094) |

Coherence was higher on 42 of 67 errors. The difference was 0.116 for
22 first run pairs and 0.072 for 45 later pairs. It was 0.098 without
the two previous QC flags. In a post hoc weighted regression of paired
coherence differences on differences in order, preceding rest, movement
and delayed displacement and raw frame changes, the intercept was 0.071
(0.018 to 0.118), with equal participant weights and participant bootstrap.
These correlated measures can reflect shared noise. Conditioning on them
does not isolate neural activity. Earlier versus later coherence in the 36
correct comparison pairs differed by 0.032 (-0.037 to 0.097).

Opposite similarity was higher for mistaken upper arm events in this subset,
but uncertain overall and in run 1. Subgroup differences remain untested.
Next compare motor region specificity against whole image and nuisance
patterns using independent masks and templates from other runs. Keep the
decoder frozen. Test run order on an unselected sample before attributing
the run 1 deficit to these findings.

## Reproduction

From the investigation workspace, use an empty output directory for a fresh
analysis. Existing image and motion files are reused. Requires NumPy, SciPy,
nibabel and curl. Compare image SHA256 values against the aggregate report.

```sh
/Users/USER/miniconda3/bin/python3 ../Thesis/scripts/fetch_arm_pairs.py status_2026-12-12_pairs status_2026-12-12_prediction_recovery/prediction_recovery.json status_2026-09-25_schedule_audit/events
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 /Users/USER/miniconda3/bin/python3 ../Thesis/scripts/measure_arm_pairs.py status_2026-12-12_pairs
/Users/USER/miniconda3/bin/python3 ../Thesis/scripts/summarize_arm_pairs.py status_2026-12-12_pairs
```

Source is OpenNeuro ds004044 raw session 1 motor BOLD in public S3.
Each scan has 232 volumes with 2 second TR. The scripts recheck all 372
schedule hashes and frozen predictions before choosing runs. Local outputs
include source images, motion traces and paired event measurements.

## Measurements

Estimate six rigid parameters against volume index 112 using fixed reference
gradients, Gaussian smoothing (0.85 voxel sigma) and linear interpolation.
Translations are in image axes in mm and rotation vectors in radians.
Check recovery on one synthetic transform per scan. This tests one displacement
and cannot establish accuracy on real motion. These are image based proxies.

* fd is the sum of absolute changes in translations and rotations (50 mm
  radius) averaged over the eight movement frames. peak_fd uses the maximum.
* delayed_fd uses the eight frames beginning three TRs after onset. All
  remaining image measures use that same delayed window. dvars is the mean
  raw frame difference RMS as a percentage of median sampled intensity.
* For patterns, resample into reference space, remove intercept, linear
  drift and six motion terms, then scale each voxel by its temporal standard
  deviation with a floor of one. Sample every eighth voxel in an eroded
  intensity mask. This is a native space diagnostic, distinct from model input.
* strength is the RMS of the mean pattern. It can include noise. coherence
  is spatial correlation between the first and last four frames averaged
  separately. opposite is average spatial correlation to the two other arm
  events in the run. mirror is shared correlation within the pair.
* rest indicates a preceding rest block. first indicates the earlier occurrence.
  Neighbors reverse across mirrored repetitions, limiting causal attribution.

Average pairs within person then weight people equally. Each metric array
contains error mean, correct mean, difference, 95% percentile limits from
20,000 participant draws (seed 20261212), median participant difference and
number of pairs with positive difference. For controls use earlier minus later.
Intervals are exploratory, conditional on fitted models and unadjusted for
multiple comparisons. No participant exclusions or classifier changes.

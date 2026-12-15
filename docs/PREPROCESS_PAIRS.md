# Repetition preprocessing controls

Protocol recorded during [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-preprocess-pairs)
before inspecting outcomes. Follow up to [correlated errors](CORRELATED_ERRORS.md).
This is an exploratory perturbation of D5 inputs, not a replacement for
the frozen specialist. There is no mirror correction during scoring.

## Design

Keep the original population model, selected grid and smoothing, training
standardization, five personal calibration runs, alignment and residual
weights fixed. Only transform the target run differently. Use event
positions and times, not their labels, to form the following groups:

* Original: center and fit a linear time trend jointly on eight events.
* Whole center: omit the time trend but retain joint centering.
* Half center: independently center positions 1 through 4 and 5 through 8.
* Half linear (primary): independently center and detrend those two halves.
* Alternating linear: independently center and detrend odd and even
  positions. This also separates mirrors but spans more of the scan.

Each group of four contains one occurrence of each movement by design.
Linear operations are applied to the temporal mean for the controls.
Replay whole run detrending in this order too and stop if more than 15
of 14,880 predictions differ from the archived processing order. Check
original D5 against its saved correctness flags and run six predictions.

The primary endpoint is change in arm error clustering: probability
both repetitions are wrong in the same run minus the corresponding
probability when pairing first and second occurrences from different
runs for the same person, movement and seed. Preserve all runs and seeds
in 20,000 paired participant bootstrap draws. Report accuracy alongside
clustering since changing the marginal error rate can change this metric.
Secondary comparisons are descriptive, without multiplicity adjustment.

Separating the occurrences removes their direct contribution to each
other's centering and trend estimates. It also changes sample size and
can introduce a mismatch with the frozen training distribution. It does
not separate calibration, acquisition, or upstream preprocessing. Neither
a change nor a null contrast establishes a physiological mechanism.

## Results

Version 1 completed all 30 folds, with zero replay mismatches.
[Aggregate results](../findings_2026-08-18_interpretation/experiments/preprocess_pairs.results.json).
Both wrong rates and excess below refer to arm pairs only.

| Target preprocessing | Overall accuracy | Arm accuracy | Within run | Across runs | Excess in points |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original | 88.92% | 87.70% | 4.01% | 3.12% | 0.89 |
| Whole center | 83.57% | 82.73% | 3.58% | 3.99% | −0.42 |
| Half center | 88.28% | 87.04% | 4.06% | 3.21% | 0.85 |
| Half linear | 73.13% | 76.30% | 9.25% | 7.19% | 2.06 |
| Alternating linear | 71.02% | 69.33% | 17.10% | 10.05% | 7.05 |

The primary half linear contrast changed excess by +1.17 points
(95% interval −0.12 to +2.45), with an 11.40 point arm accuracy loss.
Separate centering alone had similar excess to the original (change
−0.04, interval −0.54 to +0.45). Thus direct joint centering and
detrending are not necessary for the observed clustering.

Omitting the trend while keeping joint centering changed excess by
−1.31 points (−2.05 to −0.60). Both the reduction in within run double
errors and an increase across runs contributed. Arm accuracy lost 4.97
points. Clustering depends on preprocessing, but a smaller excess is not
necessarily a better classifier. Keep original D5. These controls test
target perturbation, not refitting a new pipeline end to end.

## Reproduction

Requires authorized access to the private inputs.

```sh
python3 scripts/build_preprocess_pairs.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/preprocess_pairs
kaggle kernels status kazmirfahrierniloy/thesis-arm-preprocess-pairs
kaggle kernels output kazmirfahrierniloy/thesis-arm-preprocess-pairs -p results/preprocess_pairs
```

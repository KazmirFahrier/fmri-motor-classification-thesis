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

## Reproduction

Requires authorized access to the private inputs.

```sh
python3 scripts/build_preprocess_pairs.py
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/preprocess_pairs
kaggle kernels status kazmirfahrierniloy/thesis-arm-preprocess-pairs
kaggle kernels output kazmirfahrierniloy/thesis-arm-preprocess-pairs -p results/preprocess_pairs
```

# Motor network diagnostics

Exploratory follow up to [fine motor patterns](FINE_MOTOR.md).
[Private Kaggle job](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-motor-networks)
and [source](../findings_2026-08-18_interpretation/kaggle/motor_networks/networks.py).

## Results

Version 1 completed across 62 people, 372 runs and 1488 arm events.
[Aggregate estimates](../findings_2026-08-18_interpretation/experiments/motor_networks.results.json).
This is a binary diagnostic with a separate baseline, not an update to
the frozen four class benchmark. Chance is 50 percent.

| Features | Accuracy | Participant bootstrap 95% interval |
| --- | ---: | ---: |
| Activation | 79.26% | 76.05 to 82.10% |
| All 15 correlations | 52.24% | 50.22 to 54.29% |
| All 15, successive differences | 53.51% | 51.28 to 55.69% |
| Motor and sensory | 53.39% | 50.89 to 55.99% |
| Matching regions across hemispheres | 48.83% | 46.75 to 50.91% |
| Motor and supplementary motor | 50.51% | 48.44 to 52.61% |
| Activation plus correlations | 79.09% | 75.83 to 81.92% |
| Activation plus successive difference correlations | 79.26% | 75.98 to 82.18% |

Motor and sensory signals correlated more for upper arm than forearm.
Mean Fisher z was 1.109 versus 1.030, difference 0.079 [0.028, 0.131].
After differencing, the contrast was 0.091 [0.046, 0.136]. No clear
interhemispheric difference emerged. The supplementary motor contrast
depended on preprocessing. Group arrays give forearm, upper arm, forearm
minus upper arm, and interval endpoints. Fisher z is not a correlation.

Adding correlations changed accuracy by negative 0.17 percentage points
[negative 0.78, positive 0.39]. Run 1 changed by negative 0.16 points
[negative 1.69, positive 1.21]. The differenced combination tied overall.
Across 26 selected events and five fits, the primary combination corrected
zero activation mistakes and introduced four. It corrected three decisions
on the mirrors without new mistakes there. The differenced combination
corrected three target decisions and broke six. Twenty targets stayed wrong
in all five fits under each model, not necessarily the same twenty.
Retain the frozen decoder. Test the motor and sensory contrast on independent
scans with longer time series and motion controls before interpreting it.

## Protocol

Use the archived 32 cubed sequences with native smoothing sigma 1.4 voxels.
Take eight samples from 6 through 20 seconds after onset. Map atlas labels
7, 17 and 26 into the participant grid using archived affine registration
and the first run image header. Average each parcel separately by hemisphere.
Coordinates and coverage are approximate at this resolution.

1. Compute all 15 correlations among regional time series after removing
   each event's linear trend. Clip correlations at ±0.999 and use Fisher z.
   Repeat using successive time differences instead of linear detrending.
2. Test precentral and postcentral coordination within each hemisphere.
3. Test corresponding areas across hemispheres. Also report supplementary
   motor and precentral pairs within hemispheres. Group contrasts average
   transformed correlations within person and compare forearm with upper arm.
4. Compare spatial activation alone with a fixed mixture of 90 percent
   activation and 10 percent network similarity. Train binary kernel ridge
   classifiers with penalty 1 on each of the 30 frozen subject splits.
   Activation is cosine similarity of event mean patterns after subtracting
   the scan mean of all eight task events without labels. Edge features
   are standardized using training events only, then cosine normalized.
   This is offline and presumes the event belongs to an arm class.

These short correlations can reflect shared task responses, preprocessing,
motion and other common signals. They are not evidence for causal mechanisms,
stable connectivity or a direct measure of neural communication. Eight
samples leave little information per event. Differencing is a sensitivity
check, not independent replication.

Use `kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/motor_networks`
with access to the inputs in the adjacent metadata. Keep all individual
records private. Report aggregate pointwise percentile intervals from
20000 participant resamples, seed 20261213, averaging repeated fits first.
No correction across exploratory contrasts. The 26 previously selected
errors and their mirrors are descriptive and were not used to train a
selection rule. Counts across fits are not independent observations.

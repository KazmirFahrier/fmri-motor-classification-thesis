# Why do repetition errors coincide?

Protocol recorded during [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-correlated)
before inspecting results. Exploratory analysis of original D5, not the
specialist. The specialist itself uses repetitions, so analyzing its errors
would introduce dependence by design. No classifier or threshold changes.

## Comparisons

* Primary arm contrast: probability both repetitions are wrong versus
  pairing the first with each of the five second occurrences from other
  runs for the same person, movement and seed. This controls stable person
  and movement difficulty. Different runs also use different, overlapping
  calibration sets, so this cannot isolate a causal run effect.
* Compare both wrong versus both correct for the same person and movement
  across runs. Pool decisions within movement and average eligible
  movements within person. Each person contributes once. A seed can change
  the outcome and selected preprocessing for the same physical pair.
* Use spatial Pearson correlation between mean activation maps and with
  personal class templates built from the other five runs. Separation is
  similarity to the instructed movement minus similarity to its counterpart
  (forearm versus upper arm or left versus right leg). These are diagnostic
  label based comparisons, not prediction features. They share inputs with
  D5, so they cannot independently establish a neural cause.
* Compare early versus late spatial cosine similarity, response amplitude
  and absolute amplitude difference between repetitions. These are indirect
  BOLD measures, not observed limb trajectories. Check head displacement
  and frame changes only in the previously selected [62 scans](MATCHED_ARM_PAIRS.md).
  Suppress estimates with fewer than five eligible participants.
* Correlate participant error rates for both wrong with age, recorded sex,
  mean repetition similarity, class separation and early versus late coherence.
  [Participant file](https://github.com/OpenNeuroDatasets/ds004044/blob/2.0.3/participants.tsv).
  Differences by participant are descriptive, not individual diagnoses.

Use 20,000 participant bootstrap draws for percentile 95% intervals,
preserving runs and seeds. Intervals are not adjusted for multiple
comparisons. Report counts across five seeds, not independent events.
Run 1 excess compares both wrong rates in run 1 versus runs 2 through 6.

## Results

[Version 3](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-correlated)
completed all 30 folds. [Aggregate results and private input checksum](../findings_2026-08-18_interpretation/experiments/correlated.results.json).
Version 1 stopped at an unmatched demographic ID. Version 2 stopped at
a bootstrap indexing error. Version 3 retains the full participant index
and masks missing comparisons. No outcomes or model settings were changed.

| Movement | Both wrong in same run | Both wrong across runs | Excess in points (95% interval) |
| :--- | ---: | ---: | ---: |
| Arms | 4.01% | 3.12% | 0.89 (0.10 to 1.81) |
| Legs | 3.76% | 2.67% | 1.09 (0.24 to 2.06) |
| All | 3.88% | 2.90% | 0.99 (0.33 to 1.72) |

Of 3,720 arm pair decisions across seeds, 149 had both predictions wrong.
In 128 of those, both predicted the same incorrect class. The excess in
run 1 over later runs was 1.97 points (negative 1.71 to positive 6.16),
so clustering cannot be attributed specifically to the first run.
Shared calibration, run centering and detrending can also link errors.

### Arm maps

In the 21 people with eligible matched arm comparisons, the contrast
below is both wrong minus both correct for the same movement. Units are
differences in similarity, not accuracy points.

| Measure | Difference | 95% interval |
| :--- | ---: | ---: |
| Intended template | −0.120 | −0.185 to −0.052 |
| Other arm template | +0.095 | +0.004 to +0.177 |
| Intended minus other | −0.215 | −0.312 to −0.122 |
| Similarity between repetitions | −0.069 | −0.184 to +0.039 |
| Early versus late coherence | +0.003 | −0.069 to +0.081 |

The clearest association was loss of movement specificity, not increased
similarity between the two repetitions themselves. Neither mean amplitude
nor the amplitude gap clearly differed. The corresponding leg separation
contrast was −0.097 (−0.207 to +0.013, 19 people). This is not a formal
test of a difference between arms and legs.

### Participants and execution

Across all 62 people, greater personal arm separation correlated with
fewer double errors (r = −0.298, interval −0.456 to −0.113). Average
repetition similarity and coherence had no clear association. Among 61
matched records aged 19 to 29, age (r = 0.181, −0.184 to +0.416) and
recorded sex (female indicator r = −0.110, −0.390 to +0.121) were
inconclusive. No demographics were imputed.

Only four people in the selected scans had eligible motion contrasts.
No motion effect is estimated. Neither these data nor the spatial
associations establish what movement was performed. To distinguish
execution from measurement, collect synchronized limb motion or muscle
activity. To test pipeline dependence, compare shared versus separate
preprocessing on the same repetitions before attributing clustering
to physiology. Keep the personalized specialist frozen.

## Reproduction

Use the private motion JSON files from the matched scan analysis and
authorized access to the private inputs. The builder writes a public
template and a separate private script outside the repository. Never
commit the staged script. Only the Kaggle job computes study statistics.

```sh
python3 scripts/build_correlated.py "$MOTION_DIR" "$PRIVATE_STAGE"
kaggle kernels push -p "$PRIVATE_STAGE"
kaggle kernels status kazmirfahrierniloy/thesis-arm-correlated
kaggle kernels output kazmirfahrierniloy/thesis-arm-correlated -p results/correlated
```

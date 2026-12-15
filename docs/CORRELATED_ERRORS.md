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

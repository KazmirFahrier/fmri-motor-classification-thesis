# Within participant movement variability

2026-12-13. [Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-arm-variability)
completed. [Aggregate estimates](../findings_2026-08-18_interpretation/experiments/variability.results.json)
and [analysis](../findings_2026-08-18_interpretation/kaggle/execution_variability/variability.py).

Of the [47 unresolved events](SELECTIVE.md), 26 had a mirror repetition
classified correctly by the frozen model in all five fits. These 26 pairs
span 22 people, 13 forearm and 13 upper arm errors. Twelve errors occurred
in run 1 and 14 were the earlier repetition. Selection does not allow an
estimate of the first run effect. The other 41 discordant pairs had a
favorable personal score on the error. The 36 controls had both repetitions
correct in the sampled scans, not necessarily for the same movement.

| Measure | Error | Correct | Difference and 95% interval |
| --- | ---: | ---: | --- |
| Head displacement, mm | 0.201 | 0.236 | −0.035 [−0.079, 0.009] |
| Pattern strength | 0.454 | 0.454 | −0.0002 [−0.043, 0.041] |
| Within event coherence | 0.207 | 0.188 | 0.019 [−0.045, 0.083] |
| Opposite arm similarity | 0.015 | −0.028 | 0.043 [−0.041, 0.122] |
| Personal evidence | −0.413 | 0.454 | −0.867 [−1.211, −0.542] |
| After context subtraction | −0.547 | 0.256 | −0.803 [−1.147, −0.475] |

Personal evidence favored the instructed movement on 21 correct mirrors.
The contrast is partly built into selection: all errors here were chosen
for unfavorable personal evidence. It is not independent confirmation.

Opposite arm similarity exceeded repetition similarity on 13 of 26 errors,
11 of their correct mirrors and 18 of 36 earlier control repetitions.
Mean repetition correlation was −0.007 versus 0.042 for controls, difference
−0.049 [−0.170, 0.065]. No clear evidence of excess noise or substituted
movement emerged. The error versus correct coherence gap was smaller than
in the other 41 pairs (0.019 versus 0.144; difference −0.125
[−0.222, −0.029]). This exploratory contrast does not establish execution
differences. Head motion is not limb motion. Direct task recordings or
muscle activity would be needed to check what the participant performed.
Do not relabel or exclude events.

## Reproduction

Use [the matched pair procedure](MATCHED_ARM_PAIRS.md). In a private
staging directory copy the analysis and kernel metadata. Replace the
PRIVATE_PAYLOAD marker in the staged script with base64 of zlib compressed
paired_events.json bytes. Verify input_sha256 against the uncompressed file.
Push only to a private Kaggle kernel with the indicated sources. Never
commit the staged copy or private_pairs.csv.

For each metric the array contains means for error and correct (earlier
and later for controls), difference, two percentile limits, count of
positive pair differences and mean absolute difference. Average within
people before averaging across people. Intervals use 20000 participant
draws with seed 20261213, jointly across groups for contrasts. Keys ending
in _abs compare absolute differences. Intervals are unadjusted for multiple
comparisons. No new classifier was fitted.

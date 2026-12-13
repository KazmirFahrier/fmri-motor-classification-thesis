# First run and persistent arm swaps

Exploratory audit, 2026-12-12. All 62 participants retained. Predictions and models frozen.
[Prior audit](ARM_ERROR_AUDIT.md) and [aggregate results](../findings_2026-08-18_interpretation/experiments/persistent_swaps.aggregate.json).

Acquisition times confirmed ascending motor run order for every participant.
Among 1,488 true arm events, 139 were called the opposite arm movement by the
independent decoder in all five seeds. Repeated fits share training data.

| Swap contribution among all arm events | Run 1 | Runs 2 through 6 | Difference in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| All independent swaps | 22.02% | 14.44% | 7.58 (2.32 to 12.79) |
| Persistent | 39/248 | 100/1240 | 7.66 (2.82 to 12.50) |
| Remaining seed averaged swaps | 6.29% | 6.37% | negative 0.08 (negative 2.44 to 2.37) |

38 people were worse in run 1, three tied and 21 improved relative to later runs.
Omitting any one participant leaves 6.93 to 8.48 points excess. Both directions
increased about 7.6 points. The excess exceeded the corresponding leg swap
penalty by 5.77 points (0.47 to 11.15). Arm events classified as legs were
less frequent in run 1 (1.13% versus 1.95%).

The excess was larger on first occurrences than on their mirrored repeats
(10.74 versus 4.42 points), but the difference interval spans negative 3.00
to positive 15.94. The [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9399117/)
reports practice before scanning. Neither unfamiliarity nor a brief startup
effect is established. Acquisition order cannot separate behavior from imaging effects.

## The 139 events

55 forearm and 84 upper arm events span 47 people and 105 runs. Only 12
belong to the two prior QC flags. In 22 pairs both occurrences were persistently
swapped (44 events). For 70 events the mirror was never swapped, including 67
correct in every seed. The remaining 25 had intermittently swapped mirrors.

For each persistent error compare its true arm score minus opposite arm score
against the same contrast on both opposite movement events in that run, across
five seeds. True labels are used only for this diagnostic. No ties occurred.
The balanced decoder assigns all four classes jointly given two events each.

| Correct comparisons out of ten | Events | Balanced correct all seeds | Some | None |
| --- | ---: | ---: | ---: | ---: |
| Ten | 31 | 30 | 0 | 1 |
| One through nine | 73 | 4 | 40 | 29 |
| Zero | 35 | 1 | 0 | 34 |

Perfectly ordered persistent errors occur at similar rates (5/248 versus
26/1240). The excess lies in events with imperfect ordering. A common additive
shift of the arm margin preserves these rankings. The balanced recovery counts
are conditional on independent errors and omit newly introduced mistakes.
Use independent prediction for incomplete, online or imbalanced runs.

## Replay

Run from the investigation workspace with NumPy and the repository on disk.

```sh
/Users/USER/miniconda3/bin/python3 /Users/USER/Documents/Thesis/scripts/audit_persistent_swaps.py status_2026-12-12_prediction_recovery status_2026-09-25_schedule_audit/events
```

Use [ds004044 version 2.0.3](https://github.com/OpenNeuroDatasets/ds004044/tree/2.0.3)
session 1 scans TSVs saved as scans/sub-NN.tsv inside the recovery folder.
For subjects 23, 27 and 46 use the six motor BOLD JSON sidecars per person as
scans/sub-NN_run-RR.json. Compare the printed report including 77 hashes to
the saved aggregate. The script writes persistent_events.json locally.
Contrast arrays give first, later, paired difference and percentile limits.
Average seeds within participant before 20,000 participant bootstrap draws
(seed 20261212). Intervals condition on saved fits without multiplicity adjustment.

## Next diagnostic

Recover motion estimates and aligned continuous images. For the 67 discordant
pairs compare displacement and fixed window response strength within person,
run and movement. Check occurrence order and rest adjacency, and compare with
pairs where both events were correct. Summarize by participant. This selected
subset cannot identify causes by itself. Keep every run in the benchmark.

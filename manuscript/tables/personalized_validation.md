# Personalized complete run results

All 62 participants. Scores pool five seeds on 2,976 events. Intervals
resample participants. Losses count decisions correct under D5 but
wrong under the indicated model, not unique participants or events.

| Model | Accuracy (95% interval) | Arm accuracy | Run six | Macro F1 | MCC | Losses |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original D5 | 88.92% [85.40%, 91.65%] | 87.70% | 88.79% | 0.8891 | 0.8524 | 0 |
| Frozen specialist | 90.70% [87.10%, 93.49%] | 89.50% | 90.48% | 0.9070 | 0.8761 | 3 |
| Joint | 91.12% [87.55%, 93.86%] | 90.28% | 90.93% | 0.9111 | 0.8816 | 30 |
| Regional veto | 90.45% [86.87%, 93.22%] | 89.01% | 90.36% | 0.9045 | 0.8728 | 0 |

Only run six uses exclusively earlier calibration labels. Neither
candidate has been evaluated on an independent cohort.
[Audit and limitations](../../docs/JOINT_VALIDATION.md).

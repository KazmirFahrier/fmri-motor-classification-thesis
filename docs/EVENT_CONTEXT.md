# Information available at prediction

Locked 16 December 2026 for a descriptive internal analysis, not an independent replication.
Use the archived unsmoothed 24 cubed grid, lag mean (TRs 3 through 10),
linear SVC C=0.0001, training standardization and original 30 subject splits.
No tuning. Reproduce 0.8098 mean fold accuracy within 0.0002 first.
Then report participant weighted estimates. Every participant has equal class counts.

1. Event alone, with no target reference.
2. Prefix: subtract the running mean including the current map, leaving the first map unchanged.
3. Full: subtract all eight maps' mean.
4. Detrend: additionally remove linear onset trend.
5. Counts: same detrended scores with two assignments per class.

Refit each representation in training and test. The full versus prefix contrast
changes the available context and its training representation, not just test data.
Report all adjacent paired changes, descriptive percentile intervals from 20000
participant resamples after averaging seeds, position effects, and accuracy among
true arm events in the four class task. Fixes and losses are repeated decisions.
Known event selection and upstream denoising preclude claims of live operation.
No personalization. Run privately on Kaggle with the three native smoothing shards:

```sh
kaggle kernels push -p findings_2026-08-18_interpretation/kaggle/event_context
```

## Results

[Kaggle version 1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-event-context) reproduced the archived fold average (0.8097601). Below, each participant has equal weight. [Aggregate output](../findings_2026-08-18_interpretation/experiments/event_context.results.json) includes position and seed breakdowns.

| Information | Accuracy | On true arm events | Change in percentage points (95% interval) |
| :--- | ---: | ---: | ---: |
| Event alone | 26.47% | 26.99% | Reference |
| Completed prefix | 26.06% | 28.92% | −0.40 (−1.22 to 0.38) |
| Full run mean | 77.80% | 76.32% | +51.73 (48.31 to 54.68) |
| Also remove drift | 81.00% | 79.05% | +3.21 (2.12 to 4.34) |
| Also enforce counts | 84.88% | 82.70% | +3.88 (2.90 to 4.85) |

Changes use unrounded estimates. The prefix mixes uncentered first maps with centered later maps. Even the last position, where the two centering rules give identical features, scored 22.31% versus 75.75%. Thus training distribution matters. Do not attribute the full difference to looking ahead. This does not rule out other causal representations.

Verify with `python3 scripts/check_event_context.py findings_2026-08-18_interpretation/experiments/event_context.results.json`.

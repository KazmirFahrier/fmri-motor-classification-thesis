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

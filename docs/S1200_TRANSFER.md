# S1200 schedule transfer, 16 December 2026 (Eastern)

This separate prospective sensitivity study supersedes the prohibition on
fitting only for this new estimand. The [original gate](S1200_DESIGN.md)
remains failed. There is no valid task permutation or anatomical replication
claim. The design was selected after inspecting timing but before scores.
The target is prediction for new participants conditional on these two fixed
schedules and fitted models, not generalization to new schedules.

LR: rh lf t rf lh t lf rh lh rf. RL: lh rf t lf rh lh t rf rh lf.
Only position three matches. Exact position transfer gives 10% on five
classes. For limb blocks seven positions match a training position but
none matches its label; one position is unseen. A fitted classifier can
guess there, so measure the control rather than assume zero. Direction plus position with
both schedules known is perfect. Direction, schedule and session effects
cannot be disentangled. Transfer tests robustness, not causality.

## Locked analysis

Require all 100 official unrelated roster members in ascending order, both
runs passing the pilot checks and exact order. No silent exclusions. Use
NumPy default_rng(20260824) permutation, first 60 development, last 40
held out. Train on LR only, predict RL only in different people and reverse.
No target direction enters even inner selection. Use four equally sized
development folds in permutation order. Never select the better direction.
Use the amendment LSS maps, all ten blocks for adaptation. Sample every
third voxel starting at zero on the fixed 91 by 109 by 91 MNI grid
(2 mm, origin offsets 90, minus 126, minus 72; x decreasing). No participant
derived mask. This whole volume lattice is a distinct representation,
not the original mask. Smooth in volume before sampling with reflective
boundaries. Exclude participant centering because it pools directions.

Compare raw, run centered, linear detrended after run centering, and
nested smoothing of centered maps (sigma 0, 2, 2.8, 4 mm). Fit StandardScaler
on training only and balanced linear SVC, C 0.01, 0.1, 1, 10. Maximize
inner balanced accuracy, smaller sigma then smaller C on ties. Repeat
the same classifier selection for ordinal one hot, timing (ordinal, onset,
duration) and motion (block means and standard deviations of six motion
columns) controls. These controls can reveal but cannot exclude confounding.
See [Goergen et al.](https://pubmed.ncbi.nlm.nih.gov/29288130/).

Five classes primary. Repeat without tongue as secondary, retaining
original positions. Show both directions and equal direction average.
For each held out participant average accuracy over directions (balanced
by construction). Estimate run minus raw and nested smoothing minus run.
Resample the 40 paired people 20,000 times, default_rng(20260824), marginal
95% percentile intervals and Bonferroni 97.5% intervals for the two primary
differences. Two sided centered bootstrap tests with plus one correction,
Holm at 0.05. Require positive simultaneous lower bound, adjusted p below
0.05 and positive gain in each direction for a robust conditional gain.
Degenerate differences get no test. Secondary and controls descriptive.
Uncertainty excludes training and schedule variation. No chance test.
Archive individual outputs only on private Kaggle. Never publish the roster.

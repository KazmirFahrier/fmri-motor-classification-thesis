# What does protecting task timing recover?

2 January 2027 UTC. Exploratory follow up to [temporal evidence](TEMPORAL_EVIDENCE.md). No architecture search. All comparisons use predictions for unseen people. Report 95% intervals from 20000 participant bootstrap draws after averaging repeats or directions. These intervals condition on the predictions, not on new training samples or model selection.

1. [Incremental prediction](../scripts/recovery_increment.py). Keep all 30 discovery splits, inner participant cross fitting and the previous motion probes. Compare ordinary imaging plus both motion sets against the same stack with protected imaging added. Primary measure: reduction in four class log loss, overall. Report accuracy, arm events and the reverse addition of ordinary imaging too. Require reproduction of the previous combined accuracy before reporting. A positive increment concerns these models, not proof of a neural source.
2. [Matched arm events](../scripts/recovery_increment.py). In each of 372 runs choose the closest forearm and upper arm pair by Euclidean distance over original and preserved traces, standardized within participant with equal weight per feature set. Report distance against the mean of all four candidate pairs, four class scores on the 744 selected events and all 1488 arm events, including motion alone. Labels define evaluation subsets only. This relative match has no absolute distance cutoff and cannot guarantee equivalent motion.
3. [Regional specificity](../scripts/recovery_regions.py). Apply the existing registration and Harvard Oxford atlas codes for motor (7, 26), sensory (17) and visual (22, 23, 24, 32, 36, 47, 48) within the strict mask. Compare with the boundary band outside that mask within 6 mm of the surface. Isolate each region before smoothing and standardization. Compare protected minus ordinary accuracy using the fixed 24 cubed grid, sigma 1.4, then compare gains between motor and each control. Regions differ in size and registration quality. The boundary is not pure noise.
4. [Motion overlap](../scripts/recovery_association.py). Compare discovery and [S1200](../scripts/recovery_bridge.py) at 8 to 12 seconds. For each motion column compute the fraction of squared energy projected onto the task design, average columns then runs. Relate this to each participant's protected minus ordinary accuracy by Spearman correlation. Use 62 discovery participants and the same 40 HCP evaluation participants after training on 60. Reproduce the four HCP middle window reference scores. Report directions separately as well. Different acquisition, schedules, motion estimates and preprocessing prevent causal attribution across cohorts.

## Verified results

All three private jobs completed. Logs covered 30 folds, 372 scans, 62 regional checkpoints and 100 HCP participants. The earlier combined score and all four HCP middle window scores in both directions reproduced. Results are exploratory on previously analyzed cohorts. Intervals below are nominal 95% participant bootstrap intervals, without multiplicity correction.

### Incremental value

Four class accuracy on unseen participants, in percent. Arm columns restrict scoring, not the classifier's choices.

| Inputs | All 2976 | Arms 1488 | Matched arms 744 |
| :--- | ---: | ---: | ---: |
| Both motion sets | 63.86 | 73.35 | 73.98 |
| Ordinary imaging | 82.27 | 76.01 | 75.27 |
| Protected imaging | 87.12 | 81.14 | 80.35 |
| Ordinary imaging plus motion | 87.82 | 85.03 | 84.52 |
| Protected imaging plus motion | 89.19 | 85.22 | 84.68 |
| Both imaging branches plus motion | 91.49 | 88.44 | 87.88 |

Adding protected imaging to ordinary imaging and motion reduced log loss by 0.1026 nats (0.0761 to 0.1344) and gained 3.68 points (2.72 to 4.58). Both improved in all five repeats. Adding ordinary imaging to protected imaging and motion also gained 2.30 points (1.53 to 3.10). These branches are complementary for prediction. The combined 91.49% (89.75 to 93.11) explicitly uses motion and does not replace the imaging benchmark.

Matching reduced average trace distance by 20.50% (1.971 to 1.567), but motion alone still scored 73.98%. Protected imaging added 3.36 points (1.83 to 4.87) on selected arm events over ordinary imaging plus motion. This is not a motion neutral subset.

### Regional specificity

These separate regional classifiers compare protected with ordinary regression, not the incremental contribution to the combined model.

| Region | Ordinary % | Protected % | Gain in points (95% interval) |
| :--- | ---: | ---: | ---: |
| Motor | 63.15 | 65.26 | 2.10 (0.05 to 4.18) |
| Sensory | 70.80 | 72.71 | 1.91 (−0.29 to 4.05) |
| Visual | 42.63 | 43.66 | 1.03 (−1.09 to 3.11) |
| Boundary | 58.37 | 60.62 | 2.24 (−0.09 to 4.56) |

The motor gain minus boundary gain was −0.14 points (−2.95 to 2.72). Contrasts with sensory and visual gains also included zero. Within motor cortex, legs gained 7.12 points (4.40 to 9.76), arms lost 2.92 (−6.21 to 0.43), and upper arm recall fell from 60.03% to 51.21%. Motor regions carry predictive information, but the recovery is not demonstrably motor specific.

### Why the cohorts differ

At 8 to 12 seconds, protection gained 8.10 points (6.04 to 10.21) in discovery but lost 5.13 points (−9.75 to −0.50) in HCP. HCP LR to RL dropped from 56% to 51% and RL to LR from 53% to 47.75%. Both individual direction intervals included zero. This is not an HCP evaluation of the combined classifier.

The task design captured 19.98% of measured motion energy in HCP versus 15.56% in discovery. Greater overlap did not reliably predict benefit within either cohort: Spearman rho −0.306 (−0.584 to 0.017) in HCP and 0.086 (−0.182 to 0.343) in discovery. Overlap measures timing, not whether that motion distinguishes classes. In the [previous middle window test](TEMPORAL_EVIDENCE.md), preserved motion classified at 51.68% in discovery (25% chance) but only 19.38% in HCP (20% chance). Protection may retain class informative motion in discovery but mostly nuisance variation across HCP schedules. The present comparison cannot separate that explanation from differences in tasks, motion estimation, preprocessing or acquisition direction.

### Aggregate data

[Results table](recovery_results.csv): accuracy, overlap and changes use fractions; loss uses natural logarithms. Base is ordinary imaging plus both motion sets, prior substitutes protected imaging, full includes both imaging branches and motion. Regional change is protected minus ordinary. HCP direction indices 0 and 1 mean LR to RL and RL to LR. Distance indices 0 and 1 mean closest and average. Contrasts use unrounded values.

## Private execution

Use [staging](../scripts/stage_recovery.py) with the previously staged evidence, mistiming and S1200 window inputs. Never publish these inputs, staged jobs, logs or individual records.

* [Increment v2](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-recovery-increment): recovery_increment.json. Version 1 stopped on a column selection error. Version 2 selects columns before rows.
* [Regions v1](https://www.kaggle.com/code/kazmirfahrierniloy/thesis-recovery-regions): regions.json
* [S1200 v18](https://www.kaggle.com/code/kazmirfahrier/thesis-s1200-motor-pilot): bridge.json. Version 17 failed its input check. Resubmitted through the private editor with existing secret attachments.

~~~sh
python3 scripts/stage_recovery.py increment /private/evidence /private/increment
python3 scripts/stage_recovery.py regions /private/mistiming /private/regions /private/res-02_atlas-HOCPA_desc-th25_dseg.nii.gz
python3 scripts/stage_recovery.py bridge /private/hcpwindows /private/bridge
~~~

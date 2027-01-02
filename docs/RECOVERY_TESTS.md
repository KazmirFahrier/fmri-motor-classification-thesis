# What does protecting task timing recover?

2 January 2027 UTC. Exploratory follow up to [temporal evidence](TEMPORAL_EVIDENCE.md). No architecture search. All comparisons use predictions for unseen people. Report 95% intervals from 20000 participant bootstrap draws after averaging repeats or directions. These intervals condition on the predictions, not on new training samples or model selection.

1. [Incremental prediction](../scripts/recovery_increment.py). Keep all 30 discovery splits, inner participant cross fitting and the previous motion probes. Compare ordinary imaging plus both motion sets against the same stack with protected imaging added. Primary measure: reduction in four class log loss, overall. Report accuracy, arm events and the reverse addition of ordinary imaging too. Require reproduction of the previous combined accuracy before reporting. A positive increment concerns these models, not proof of a neural source.
2. [Matched arm events](../scripts/recovery_increment.py). In each of 372 runs choose the closest forearm and upper arm pair by Euclidean distance over original and preserved traces, standardized within participant with equal weight per feature set. Report distance against the mean of all four candidate pairs, four class scores on the 744 selected events and all 1488 arm events, including motion alone. Labels define evaluation subsets only. This relative match has no absolute distance cutoff and cannot guarantee equivalent motion.
3. [Regional specificity](../scripts/recovery_regions.py). Apply the existing registration and Harvard Oxford atlas codes for motor (7, 26), sensory (17) and visual (22, 23, 24, 32, 36, 47, 48) within the strict mask. Compare with the boundary band outside that mask within 6 mm of the surface. Isolate each region before smoothing and standardization. Compare protected minus ordinary accuracy using the fixed 24 cubed grid, sigma 1.4, then compare gains between motor and each control. Regions differ in size and registration quality. The boundary is not pure noise.
4. [Motion overlap](../scripts/recovery_association.py). Compare discovery and [S1200](../scripts/recovery_bridge.py) at 8 to 12 seconds. For each motion column compute the fraction of squared energy projected onto the task design, average columns then runs. Relate this to each participant's protected minus ordinary accuracy by Spearman correlation. Use 62 discovery participants and the same 40 HCP evaluation participants after training on 60. Reproduce the four HCP middle window reference scores. Report directions separately as well. Different acquisition, schedules, motion estimates and preprocessing prevent causal attribution across cohorts.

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

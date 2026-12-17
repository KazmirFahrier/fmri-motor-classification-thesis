# S1200 design lock, 16 December 2026

Separate 2017 study, before any imaging scores. The 2025 protocol remains
unchanged. Use only the official BALSA HCP YA 100 Unrelated Subjects group,
sorted ascending, with S1200 motor data. Relatedness is by provider designation,
not reconstructed from restricted records. Do not replace exclusions or count
these people as independent of a later 2025 analysis.

## Design audit and decision

Private Kaggle version 5 matched all 100 distinct roster entries to 16
nonempty objects each (47,041,546,758 bytes declared). It read 1,000
timing files and checked headers for 600 other objects. All 200 runs had
two rows per movement and no detected overlaps. This is not imaging QC.
The private manifest uses sorted roster position and records sizes and ETags.

There was exactly one LR order, one RL order and one joint order across
100 participants. Consequently (direction, ordinal block) determines every
label. This is a design property, not a measured brain decoding accuracy.
Across subjects a position lookup trained on any complete participant would
be perfect even without imaging. This does not prove imaging uses that cue.

Independent shuffles within runs destroy the shared order. Permuting intact
paired schedules between participants yields only the identity. There is
no documented assignment distribution supporting synchronized shuffles
of positions. Swapping directions also changes acquisition. Do not issue
a task p value, run 200 invalid refits, or claim confirmation. Per the
[S1200 gates](S1200_MOTOR.md), halt before classifier fitting. Neither
contrast is tested; this is not a negative effect estimate.

## Frozen analysis if the design gate can be resolved

Retain the [amendment](HCP_AMENDMENT.md) and [original definitions](HCP_EXTERNAL_REPLICATION_PROTOCOL.md)
for both outcomes, all five preprocessing conditions, the block model,
C and sigma grids, tie breaks, splitting and inference. Participant is the
independent unit. Average correctness across five seeds within participant.
Report paired run minus raw and nested smoothing minus run with 20,000
participant bootstrap draws, seed 20260824, marginal 95% and simultaneous
97.5% percentile intervals and Holm adjusted centered tests at 0.05.
These paired tests cannot substitute for the task null. No mask or
permutation draws are authorized until a dated amendment identifies a
verified reference mask and a defensible randomization law. Seek the
original scheduling constraints or an independently counterbalanced cohort.

Only technical QC may continue: verify both full runs with the version 4
pilot, including finite images, motion, affine agreement, timing and design
rank. Treat transport errors as unresolved, not participant exclusions.
Keep individual records private. Run the audit functions in the private
pilot notebook after defining check_run and pilot, passing the official
roster to audit_roster and then validate_images. Never publish that notebook.

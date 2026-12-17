# S1200 motor replication

Separate study authorized 16 December 2026, before any scoring. The 2017
S1200 release is not the 2025 release. Never pool releases or count overlap as
independent replication. Aim: test run centering and spatial smoothing on
unrelated participants, not transfer weights or reproduce arm labels.

## Access pilot

Use [BALSA S3 access](https://groups.google.com/a/humanconnectome.org/g/hcp-users/c/oNSFr_BJKko)
for the HCP Open Access bucket. Check the [release manual](https://humanconnectome.org/storage/app/media/documentation/s1200/HCP_S1200_Release_Reference_Manual.pdf).
No unrestricted AWS account keys, login passwords, restricted family data,
credentials or generated notebooks belong in this repository.

Build outside Git with `python3 scripts/build_s1200_motor.py PRIVATE_DIRECTORY`
and supply the single pilot ID on stdin. The first member of the previously
verified unrelated roster is used for transport testing only. Validate the
S1200 roster separately before defining the analysis cohort.
Use the [private notebook](https://www.kaggle.com/code/kazmirfahrier/thesis-s1200-motor-pilot).
Attach `access key` and `secret access key` through Kaggle
Secrets. Save and run from the editor after attaching. Never print secrets.

Only HEAD the 16 required objects in the two motor result directories, then
retrieve them from S3 directly into temporary Kaggle storage if all checks
pass. Each direction requires one volumetric time series, a mask, motion
regressors and five timing files. Check sizes and object versions, then
geometry, timing, design rank and finite values. No bucket listing or archive
download. Delete temporary files at context exit. Only an aggregate status
is written. This audit does not classify events or retain scans for training.

## Pilot status

On 16 December 2026 version 1 could not read the secrets. Version 2 read
both but received HTTP 403 during metadata checks. Version 3 repeated the
check and requested byte zero of the first denied object (LR motion).
S3 returned `SignatureDoesNotMatch`. No files were retrieved. Notebook
completion is not evidence of access or replication.

Version 4 used the replacement labels above. The private Kaggle report
returned `eligible_pilot`, `passed: true`, 16 objects (470,965,498 bytes),
two runs and 20 blocks for one participant. Temporary scans were not saved
as notebook outputs. This confirms direct S3 retrieval and input validation,
not cohort eligibility, accuracy or a replicated effect.

## Gates before scoring

See the [version 5 decision](S1200_DESIGN.md) and [audit cell](../scripts/s1200_audit.py).
The exchangeability gate did not pass. No classification is authorized.

Confirm permission and provenance, verify the 100 unrelated roster against S1200,
record missing files and eligibility, audit schedules and freeze the common
mask, representation, folds and valid permutation unit in a separate commit.
Retain the [analysis contrasts](HCP_AMENDMENT.md) and five and four class
outcomes unless amended before scoring. If eligibility or exchangeability
fails, stop rather than replace participants or change the null after scoring.
Keep cohort scoring private and separate from credentialed retrieval.

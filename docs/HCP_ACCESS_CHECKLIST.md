# External Data Access Checklist

Status on 2026-12-16: signed in access was verified on [BALSA](https://balsa.wustl.edu/project?project=HCP_YA).
The official 100 Unrelated Subjects group has 100 distinct IDs. Counts alone
do not establish eligibility. No HCP outcome has been evaluated.

The processed Task fMRI 3T Recommended selection totals 905 GB. The 66 GB
motor only option is unprocessed and not interchangeable. A 9.08 GB single
participant pilot started via Aspera. Do not queue the full package.

## Acquisition decision, 16 December 2026

Do not queue the cohort on the laptop. The goal is two processed MOTOR runs,
not all seven tasks. The [BALSA news page](https://balsa.wustl.edu/news/index)
reports that HCP imaging downloads via Aspera were suspended on December 16.
An existing transfer can still show activity. Do not assume completion or
restart it based on a partial archive size. Keep its source and checkpoint.

* **2025, direct to Kaggle:** no supported file endpoint verified. The
  [HCP team described selective REST access as planned](https://groups.google.com/a/humanconnectome.org/g/hcp-users/c/kyxi3tsJ56A/m/qlsCPotbAgAJ).
  A package catalog is not an authenticated file service. Ask HCP support
  whether the 2025 LR and RL processed motor directories can be delivered
  through an approved file API, a scoped download link or a custom package.
* **2025, remote staging:** after service restoration, use an institutionally
  approved host with supported transfer software, one archive at a time.
  Verify MD5, select the 16 pilot files, verify the private upload and audit
  before proceeding. This caps working storage but does not reduce source
  traffic if the provider still requires complete packages. Benchmark one
  transfer and check storage, egress costs and retention before scaling.
* **2017, optional separate study:** [S3 keys from BALSA](https://groups.google.com/a/humanconnectome.org/g/hcp-users/c/oNSFr_BJKko)
  apply to S1200. Selective object retrieval from an approved environment
  is a candidate, not a tested route here. It needs a separate protocol,
  authorized access, release specific file names, grouping and checks.
  [HCP advises against mixing releases](https://www.humanconnectome.org/study/hcp-young-adult/document/hcp-young-adult-2025-release).
  The two releases are not independent cohorts.

The [private Kaggle catalog check](https://www.kaggle.com/code/kazmirfahrier/thesis-hcp-catalog)
matched eight filenames per direction in the official 2025 Appendix III:
one cleaned volume, one mask, one motion table and five event files.
The [record](../findings_2026-08-18_interpretation/experiments/hcp_catalog.results.json) verifies documentation only, not actual imaging access,
archive completeness or speed. No participant files were requested in this test.

Do not send BALSA login cookies or passwords to a notebook. Separate authorized
retrieval from offline scoring. No alternative source is approved by this note.

## Private pilot

Follow the [2025 directory specification](https://humanconnectome.org/storage/app/media/documentation/HCP-YA2025/HCP-YA_2025_Release_Appendix_III.pdf#page=56).
The one time staging command is `python3 scripts/stage_hcp_motor_pilot.py --submit-private PATH_TO_FINAL_ZIP`.
Use only the authorized account, after confirming private processing permission
and the selected roster entry. Never run concurrently or reuse an existing upload.
Wait up to 24 hours for ZIP and MD5, verify the archive, then repackage 16
allowlisted files under neutral names. Only the private dataset and private
offline kernel may receive the bundle. Retain source locally. No public scans,
event tables, identifiers, membership lists, secrets or individual predictions.

The [pilot](../findings_2026-08-18_interpretation/kaggle/hcp_motor_pilot/pilot.py) checks both motor directions,
image geometry, motion, event counts and design rank. Inspect audit.json before
scaling. This is eligibility testing, not classification. The 2025 release
includes ICA cleaned volumes rather than the originally proposed minimally
processed inputs. BALSA cautions against interpreting volumetric data alone.
Run masks are not a common atlas mask. Before scoring, freeze an explicit
representation amendment, common mask and schedule based null, or stop.
Do not silently substitute older S1200 data. See [analysis amendment](HCP_AMENDMENT.md).

The [official HCP release page](https://www.humanconnectome.org/study/hcp-young-adult)
identifies the 2025 update. Imaging access requires an account and acceptance of the
applicable terms. [Restricted family information](https://www.humanconnectome.org/study/hcp-young-adult/document/quick-reference-open-access-vs-restricted-data)
requires the appropriate approval. No credentials or restricted family data belong
in the public repository or in chat.

## Synthetic archive test

On 16 December 2026 the [private Kaggle test](https://www.kaggle.com/code/kazmirfahrier/thesis-hcp-audit-fixture)
accepted two generated NIfTI runs and 20 blocks in a 16 file archive.
It rejected overlapping timings, a rank deficient motion design and a missing block.
The [output](../findings_2026-08-18_interpretation/experiments/hcp_audit_fixture.results.json) identifies the source digest.
This checks the reader and eligibility logic, not actual scans, upload permissions,
or classification. The job has no dataset mounts and uses temporary input and output paths.

```sh
python3 scripts/build_hcp_audit_fixture.py /tmp/hcp_fixture
kaggle kernels push -p /tmp/hcp_fixture
```

Use Aspera's activity window for progress. A partial ZIP can occupy nearly
the final space well before completion. Only a finalized archive with the
matching BALSA checksum can proceed. The watcher exits after 24 hours of waiting;
check its log and the private dataset status before considering any retry.

## Original access requirements

Visit [ConnectomeDB powered by BALSA](https://balsa.wustl.edu/) and establish whether
you or your supervisor have an account approved for HCP Young Adult 2025. Read and
accept the data terms yourself if appropriate for the research. If your institution
requires a secondary analysis determination, obtain it before downloading data.

After access is established, provide only the local authorized data directory or
the location of a configured account connection. Do not provide a password here.

## Research Preparation

Before downloading large imaging files, verify whether an official unrelated subset
is available for this release. Otherwise arrange approved family metadata with the
supervisor or qualified investigator. Do not infer unrelatedness from subject IDs.
Archive a release and eligibility manifest, amend the unresolved analysis details in
the audit record, and freeze executable tests before inspecting external outcomes.

Storage remains bounded: request only the selected participants' motor task files,
validate a small acquisition sample first, process one subject at a time, and preserve
derived maps and checksums. Do not download the entire HCP collection.

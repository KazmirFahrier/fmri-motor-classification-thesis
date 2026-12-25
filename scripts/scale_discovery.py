"""Kaggle body assembled by stage_scale.py."""
from tempfile import TemporaryDirectory


def rebuild(subject, archive, original):
    corrected = corrected_records(original)
    output = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "scan.nii.gz"
        for run in RUNS:
            stem = f"{subject}_ses-1_task-motor_run-{run}_space-T1w_desc-preproc_bold_denoised.nii.gz"
            assert fetch(f"{BUCKET}/derivatives/fmriprep/{subject}/{stem}", path)
            scan = np.asanyarray(nib.load(str(path)).dataobj, dtype=np.float32)
            cache = {}

            def windows(records):
                rows = [r for r in records if r["run_id"] == run]
                assert len(rows) == 8
                times = np.array([r["event_start"] for r in rows])[:, None] + OFFSET + np.arange(LENGTH)
                assert times.min() >= 0 and times.max() < scan.shape[3]
                for t in np.unique(times):
                    if t not in cache:
                        base = zscore(resize(scan[..., t], EXTRACTION_SHAPE))
                        cache[t] = zscore(resize(base, FEATURE_SHAPE)).ravel()
                return np.stack([np.stack([cache[t] for t in row]) for row in times])

            np.testing.assert_allclose(windows(original), archive[8*(run-1):8*run], atol=2e-5, rtol=2e-5)
            output.append(windows(corrected))
            del scan
            path.unlink()
            print("scan verified", run, flush=True)
    return np.concatenate(output), corrected


def study():
    x, y, _ = load()
    raw = x.reshape(len(y), -1).astype(np.float32)
    full = (x - x.mean(1, keepdims=True)).reshape(raw.shape).astype(np.float32)
    result = dict(variance=partition(x, y), seeds=seeds, events=len(y), participants=62)
    scores = {}
    ratios, mismatch = [], 0
    for i, seed in enumerate(seeds):
        people = np.random.default_rng(seed).permutation(62)
        for j in range(6):
            test = np.isin(np.arange(len(y)) // 48, people[j::6])
            pred, ratio = compare((raw[~test], raw[test]), (full[~test], full[test]),
                                  y[~test], (1e-4, 1e-4))
            ratios.append(ratio)
            mismatch += int((pred["global"] != pred["cost"]).sum())
            for key, p in pred.items():
                scores.setdefault(key, np.full((5, len(y)), -1))[i, test] = p == y[test]
        print("completed seed", seed, flush=True)
    assert all((a >= 0).all() for a in scores.values())
    result.update(aggregate({k: v.reshape(5, 62, 48) for k, v in scores.items()}),
                  cost_multipliers=ratios, disagreements=mismatch)
    Path("scale_discovery.json").write_text(json.dumps(result, indent=2, allow_nan=False))


study()

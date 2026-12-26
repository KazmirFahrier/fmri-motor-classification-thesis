"""Kaggle extension for the two archived scaling jobs."""
from threadpoolctl import threadpool_limits

REFERENCE_COMPARE = compare
REFERENCE_AGGREGATE = aggregate
FIT_ROWS = []
BANDS = ("pc1_10", "pc11_50", "pc51_200", "pc201_end")


def classify_band(kernel, cross, labels, hcp):
    energy = float(np.trace(kernel) / len(labels))
    assert np.isfinite(energy) and energy > 0
    model = SVC(kernel="precomputed", C=1 / energy, random_state=0,
                class_weight="balanced" if hcp else None)
    model.fit(kernel, labels)
    return model.predict(cross) if hcp else model.decision_function(cross).argmax(1)


def contrasts(labels, classes):
    indicator = (labels[:, None] == classes).astype(float)
    counts = indicator.sum(0)
    assert np.all(counts > 0) and np.all(indicator.sum(1) == 1)
    weights = indicator / counts
    return weights - weights.mean(1, keepdims=True)


def bands(a, b, labels, test_labels, hcp):
    full, cross = a @ a.T, b @ a.T
    pred = {"full": classify_band(full, cross, labels, hcp)}
    # Remove only floating point centering residue before the covariance eigensolve.
    m = full.mean(0)
    k = full - m - m[:, None] + m.mean()
    q = cross - m - cross.mean(1, keepdims=True) + m.mean()
    vals, u = np.linalg.eigh(k)
    vals, u = vals[::-1], u[:, ::-1]
    assert vals[199] > 0 and vals.min() > -1e-8 * vals[0]
    cumulative = np.cumsum(vals.clip(min=0)) / np.trace(k)
    cuts = [0, 10, 50, 200, len(vals)]
    ranges = dict(zip(BANDS, zip(cuts[:-1], cuts[1:])))
    ranges.update(first50=(0, 50), after50=(50, len(vals)))
    for pct in (50, 90):
        ranges[f"leading{pct}"] = (0, int(np.searchsorted(cumulative, pct / 100)) + 1)
    residual, test_residual = k.copy(), q.copy()
    qu = q @ u
    for name, (left, right) in ranges.items():
        axes = u[:, left:right]
        train = (axes * vals[left:right].clip(min=0)) @ axes.T
        test = qu[:, left:right] @ axes.T
        pred[name] = classify_band(train, test, labels, hcp)
        if name in BANDS:
            residual -= train
            test_residual -= test
    assert np.linalg.norm(residual) < 1e-7 * np.linalg.norm(k)
    assert np.linalg.norm(test_residual) < 1e-7 * np.linalg.norm(q)

    # Class contrasts use the test labels only after all predictions are fixed.
    classes = np.unique(labels)
    left_scores = u.T @ contrasts(labels, classes)
    right_scores = qu.T @ contrasts(test_labels, classes)
    signal = (left_scores**2).sum(1) * vals.clip(min=0)
    alignment = (left_scores * right_scores).sum(1)
    total = np.trace(k) / len(labels) * len(classes)
    stats = {}
    for name, (i, j) in ranges.items():
        stats[name] = dict(components=j-i, energy=float(vals[i:j].sum()/vals.sum()),
                           training_share=float(signal[i:j].sum()/signal.sum()),
                           alignment=float(alignment[i:j].sum()/total),
                           signed_share=(float(alignment[i:j].sum()/alignment.sum())
                                         if abs(alignment.sum()) > 1e-12*total else None))
    return pred, stats


def compare(raw, centered, labels, costs, hcp=False, *, test_labels):
    pred, ratio = REFERENCE_COMPARE(raw, centered, labels, costs, hcp)
    row = {}
    for key, reference in (("fixed", raw[0]), ("voxel", centered[0])):
        a, b = transform(*centered, reference, hcp)
        answers, row[key] = bands(a, b, labels, test_labels, hcp)
        pred.update({key + ":" + name: p for name, p in answers.items()})
        del a, b
    FIT_ROWS.append(row)
    print("subspace fit", len(FIT_ROWS), flush=True)
    return pred, ratio


def aggregate(acc):
    for key in ("fixed", "voxel"):
        np.testing.assert_allclose(acc[key + ":full"].mean((1, 2)), EXPECTED[key],
                                   rtol=0, atol=1e-10)
    n = acc["raw"].shape[1]
    assert len(FIT_ROWS) == {62: 30, 40: 2}[n]
    weights = np.random.default_rng(20261226).multinomial(n, np.ones(n)/n, 20000)/n

    def stats(v):
        p = v.mean((0, 2))
        return dict(mean=float(p.mean()), repeats=v.mean((1, 2)).tolist(),
                    ci=np.quantile(weights @ p, [.025, .975]).tolist())

    result = REFERENCE_AGGREGATE({k: v for k, v in acc.items() if ":" not in k})
    scores, changes = {}, {}
    for name in ["full", *FIT_ROWS[0]["fixed"]]:
        fixed, voxel = (acc[k + ":" + name].astype(float) for k in ("fixed", "voxel"))
        scores[name] = dict(fixed=stats(fixed), voxel=stats(voxel),
                            voxel_minus_fixed=stats(voxel-fixed))
    for key in ("fixed", "voxel"):
        for part in ("first50", "after50"):
            changes[key + "_full_minus_" + part] = stats(
                acc[key + ":full"].astype(float) - acc[key + ":" + part])
    return dict(result, bands=scores, ablations=changes, fits=FIT_ROWS)

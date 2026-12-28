"""Class probes, assembled after the archived discovery code."""
PAIRS = {}
PRED = {}
GEOMETRY = {}
GROUPS = {"legs": (0, 1), "arms": (2, 3)}


def probe(name, train, test, labels):
    for group, (lo, hi) in GROUPS.items():
        mask = np.isin(labels, (lo, hi))
        kernel = train[mask][:, mask]
        energy = np.trace(kernel) / mask.sum()
        assert energy > 0
        model = SVC(kernel="precomputed", C=1/energy, random_state=0)
        model.fit(kernel, labels[mask])
        tag = name + ":" + group
        PAIRS[tag] = model.predict(test[:, mask])
        contrast = (labels == hi)/(labels == hi).sum() - (labels == lo)/(labels == lo).sum()
        # Normalize against full training energy to keep bands additive.
        if name == "full":
            GEOMETRY[group] = np.trace(train) / len(labels)
        PAIRS[tag + ":projection"] = test @ contrast / GEOMETRY[group]


def collect(seed, mask, pred):
    for tag, values in pred.items():
        if ":" in tag:
            out = PRED.setdefault(tag, np.full((5, len(mask)), np.nan))
            assert np.isnan(out[seed, mask]).all()
            out[seed, mask] = values


def report(y, prior):
    assert all(np.isfinite(p).all() for p in PRED.values())
    for c in range(4):
        assert np.all((y == c).reshape(-1, 8).sum(1) == 2)
    weights = np.random.default_rng(20261227).multinomial(62, np.ones(62)/62, 20000)/62

    def stats(matrix):
        return dict(mean=float(matrix.mean()), repeats=matrix.mean(1).tolist(),
                    ci=np.quantile(weights @ matrix.mean(0), [.025, .975]).tolist())

    def select(values, mask):
        return values[:, mask].reshape(5, 62, -1).mean(2)

    result = {}
    for name, refs in PRIOR.items():
        row, gains = {}, {}
        result[name] = row
        prefixes = ["fixed:" + name, "voxel:" + name]
        four = [PRED[p] for p in prefixes]
        for p, ref in zip(four, ("fixed", "voxel")):
            np.testing.assert_allclose((p == y).mean(1), refs[ref], rtol=0, atol=1e-10)
            row[ref + "_confusion"] = np.bincount(
                (4*y+p).astype(int).ravel(), minlength=16).reshape(4, 4).tolist()

        def compare_metric(tag, a, b):
            gains[tag] = b-a
            row[tag] = dict(fixed=stats(a), voxel=stats(b), change=stats(b-a))

        def accuracy(tag, preds, mask):
            a, b = [p == y for p in preds]
            compare_metric(tag, select(a, mask), select(b, mask))
            row[tag].update(corrected=int((~a & b)[:, mask].sum()),
                            lost=int((a & ~b)[:, mask].sum()))

        for c, label in enumerate(("left_leg", "right_leg", "forearm", "upper_arm")):
            accuracy(label, four, y == c)
        for group, (lo, hi) in GROUPS.items():
            mask = np.isin(y, (lo, hi))
            accuracy(group, four, mask)
            accuracy(group+"_binary", [PRED[p+":"+group] for p in prefixes], mask)
            compare_metric(group+"_swap", *[select(p == lo+hi-y, mask) for p in four])
            projections = [PRED[p+":"+group+":projection"] for p in prefixes]
            compare_metric(group+"_alignment", *[
                select(v, y == hi) - select(v, y == lo) for v in projections])
        for suffix in ("", "_binary"):
            row["gain_difference"+suffix] = stats(gains["arms"+suffix]-gains["legs"+suffix])
    for prefix in ("fixed:", "voxel:"):
        for group in GROUPS:
            tail = ":"+group+":projection"
            np.testing.assert_allclose(sum(PRED[prefix+b+tail] for b in BANDS),
                                       PRED[prefix+"full"+tail], atol=1e-7)
    return dict(participants=62, events=len(y), seeds=seeds, bands=result)

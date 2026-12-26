"""Shared Kaggle analysis. Loaded after the archived scaling definitions."""
from threadpoolctl import threadpool_limits

GRID = (.001, .01, .1, 1., 10., 100., 1000.)
geometry_rows = []
original_compare = compare


def decompose(x, y):
    n, runs, events, d = x.shape
    classes = np.unique(y)
    k = len(classes)
    assert events == 2*k and y.shape == x.shape[:3]
    assert np.all(np.sort(y, axis=2) == classes.repeat(2))
    ix = np.argsort(y, axis=2, kind="stable")
    cells = np.take_along_axis(x, ix[..., None], axis=2).reshape(n, runs, k, 2, d)
    rc = cells.mean(3, dtype=float)
    pc = rc.mean(1, keepdims=True)
    run = rc.mean(2, keepdims=True)
    person = pc.mean(2, keepdims=True)
    movement = pc.mean(0, keepdims=True)
    grand = person.mean(0, keepdims=True)

    def ss(z):
        return float(np.vdot(z, z))

    total = ss(x - grand.reshape(d))
    terms = dict(person=runs*events*ss(person - grand),
                 run_in_person=events*ss(run - person),
                 movement=n*runs*2*ss(movement - grand),
                 person_movement=runs*2*ss(pc - person - movement + grand),
                 run_movement=2*ss(rc - run - pc + person),
                 residual=ss(cells - rc[..., None, :]))
    np.testing.assert_allclose(sum(terms.values()), total, rtol=1e-8)
    return dict(shape=list(x.shape), total=total,
                fractions={key: val/total for key, val in terms.items()})


def spectrum(kernel, a):
    # Remove the residual rounding offset for covariance only.
    m = kernel.mean(0)
    eig = np.linalg.eigvalsh(kernel - m - m[:, None] + m.mean())[::-1]
    assert eig[0] > 0 and eig.min() >= -1e-8*eig[0]
    eig = eig.clip(min=0)
    p = eig/eig.sum()
    cumulative = np.cumsum(p)
    pr = float(1/(p @ p))
    ceiling = min(len(a)-1, a.shape[1])
    energy = float(np.trace(kernel)/len(a))
    return dict(energy=energy, per_feature=energy/a.shape[1],
                active=int(np.count_nonzero(np.ptp(a, axis=0))),
                top1=float(p[0]), top10=float(cumulative[9]),
                rank90=int(np.searchsorted(cumulative, .9)+1),
                participation=pr, relative_pr=pr/ceiling,
                entropy_rank=float(np.exp(-p[p > 0] @ np.log(p[p > 0]))),
                cumulative={str(q): float(cumulative[int(np.ceil(q*ceiling))-1])
                            for q in (.01, .05, .1, .25, .5, .75, 1.)})


def compare(raw, centered, labels, costs, hcp=False):
    predictions, ratio = original_compare(raw, centered, labels, costs, hcp)
    row = {}
    for name, (train, test), ref in (
        ("raw", raw, raw[0]), ("fixed", centered, raw[0]), ("voxel", centered, centered[0])
    ):
        a, b = transform(train, test, ref, hcp)
        kernel, cross = a @ a.T, b @ a.T
        stats = spectrum(kernel, a)
        del a, b
        stats["original_normalized_C"] = costs[int(name != "raw")] * stats["energy"]
        stats["support"] = []
        for level in GRID:
            model = SVC(kernel="precomputed", C=level/stats["energy"],
                        class_weight="balanced" if hcp else None, random_state=0)
            model.fit(kernel, labels)
            predictions[f"{name}:{level}"] = (model.predict(cross) if hcp
                                               else model.decision_function(cross).argmax(1))
            stats["support"].append(len(model.support_)/len(labels))
        row[name] = stats
        del kernel, cross
    np.testing.assert_allclose(row["voxel"]["energy"]/row["fixed"]["energy"], ratio)
    row["retained"] = row["fixed"]["energy"]/row["raw"]["energy"]
    row["multiplier"] = ratio
    geometry_rows.append(row)
    print("geometry fit", len(geometry_rows), flush=True)
    return predictions, ratio


original_aggregate = aggregate


def aggregate(acc):
    for key in ("raw", "fixed", "global", "voxel"):
        np.testing.assert_allclose(acc[key].mean((1, 2)), EXPECTED[key], atol=1e-10, rtol=0)
    out = original_aggregate({k: v for k, v in acc.items() if ":" not in k})
    n = acc["raw"].shape[1]
    weights = np.random.default_rng(20261225).multinomial(n, np.ones(n)/n, 20000)/n

    def summary(v):
        means = v.mean((0, 2))
        return dict(mean=float(means.mean()), repeats=v.mean((1, 2)).tolist(),
                    ci=np.quantile(weights @ means, [.025, .975]).tolist())

    curves = {}
    for level in GRID:
        arms = {k: acc[f"{k}:{level}"].astype(float) for k in ("raw", "fixed", "voxel")}
        curves[str(level)] = dict(scores={k: summary(v) for k, v in arms.items()},
                                  voxel_minus_fixed=summary(arms["voxel"] - arms["fixed"]),
                                  fixed_minus_raw=summary(arms["fixed"] - arms["raw"]))
    assert len(geometry_rows) == (2 if len(acc["raw"]) == 2 else 30)
    out.update(curves=curves, fits=geometry_rows, grid=GRID)
    return out

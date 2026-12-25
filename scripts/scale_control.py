"""Matched training energy controls, shared across private Kaggle jobs."""
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


def transform(train, test, reference, hcp):
    if hcp:
        scaler = StandardScaler().fit(reference)
        scaler.mean_ = train.mean(axis=0, dtype=float)
        return scaler.transform(train).astype(float), scaler.transform(test).astype(float)
    mu = train.mean(0, dtype=float).astype(np.float32)
    sd = reference.std(0, dtype=float)
    sd[sd < 1e-8] = 1
    return tuple(((x - mu) / sd.astype(np.float32)).astype(float) for x in (train, test))


def compare(raw, centered, labels, costs, hcp=False):
    kernels = {}
    for key, (train, test), ref in (
        ("raw", raw, raw[0]), ("fixed", centered, raw[0]), ("voxel", centered, centered[0])
    ):
        a, b = transform(train, test, ref, hcp)
        kernels[key] = (a @ a.T, b @ a.T)
        del a, b
    ratio = float(np.trace(kernels["voxel"][0]) / np.trace(kernels["fixed"][0]))
    assert np.isfinite(ratio) and ratio > 0
    kernels["global"] = tuple(k * ratio for k in kernels["fixed"])
    np.testing.assert_allclose(np.trace(kernels["global"][0]), np.trace(kernels["voxel"][0]))
    kernels["cost"] = kernels["fixed"]
    out = {}
    for key, (kernel, cross) in kernels.items():
        c = costs[0] if key == "raw" else costs[1]
        model = SVC(kernel="precomputed", C=c * (ratio if key == "cost" else 1),
                    random_state=0, class_weight="balanced" if hcp else None)
        model.fit(kernel, labels)
        out[key] = model.predict(cross) if hcp else model.decision_function(cross).argmax(1)
    return out, ratio


def aggregate(acc):
    # Arrays: repeats or directions, participants, events.
    n = acc["raw"].shape[1]
    w = np.random.default_rng(20261225).multinomial(n, np.ones(n)/n, 20000)/n

    def stats(a):
        p = a.mean((0, 2))
        return dict(mean=float(p.mean()), ci=np.quantile(w @ p, [.025, .975]).tolist(),
                    repeats=a.mean((1, 2)).tolist())

    pairs = [("global", "fixed"), ("voxel", "global"), ("voxel", "raw"), ("voxel", "fixed")]
    return dict(scores={k: stats(v) for k, v in acc.items()},
                changes={a + "_minus_" + b: stats(acc[a].astype(float) - acc[b]) for a, b in pairs})

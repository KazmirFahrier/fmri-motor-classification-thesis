"""Synthetic HCP mechanism checks only. No participant data or scores."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import gamma
from scipy.ndimage import gaussian_filter
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def regressors(n, tr, events):
    dt = tr / 16
    t = np.arange(0, 32, dt)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    grid = np.arange(n * 16) * dt
    design = []
    for start, duration in events:
        if not (0 <= start < start + duration <= n * tr):
            raise ValueError("invalid timing")
        box = ((grid >= start) & (grid < start + duration)).astype(float)
        design.append(np.convolve(box, h / h.sum())[:len(grid):16])
    return np.array(design).T


def lss_weights(task, motion):
    n, blocks = task.shape
    if blocks != 10 or motion.shape != (n, 6):
        raise ValueError("unexpected task or motion layout")
    nuisance = np.column_stack((motion, np.diff(motion, axis=0, prepend=motion[:1]),
                                np.ones(n), np.linspace(-1, 1, n)))
    weights = []
    for target in task.T:
        design = np.column_stack((target, task.sum(1)-target, nuisance))
        if not np.isfinite(design).all() or np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("invalid design")
        weights.append(np.linalg.pinv(design)[0])
    return np.stack(weights)


def representations(maps, spacing):
    # One participant at a time: run, block, then three spatial dimensions.
    assert maps.shape[:2] == (2,10) and maps.ndim == 5
    centered = maps - maps.mean(1, keepdims=True)
    order = np.arange(10) - 4.5
    q = (order / np.linalg.norm(order)).reshape(1,10,1,1,1)
    yield "raw", maps
    yield "participant", maps - maps.mean((0,1), keepdims=True)
    yield "run", centered
    yield "detrend", centered - q * (q*centered).sum(1, keepdims=True)
    for sigma in (2., 2.8, 4.):
        yield str(sigma), gaussian_filter(centered, [0,0,*(sigma/np.array(spacing))])


def splits(groups, k, seed):
    ids = np.unique(groups)
    if len(ids) < k:
        raise ValueError("too few families")
    for part in np.array_split(np.random.default_rng(seed).permutation(ids), k):
        held = np.isin(groups, part)
        yield np.flatnonzero(~held), np.flatnonzero(held)


def smoke():
    rng = np.random.default_rng(20260824)
    task = regressors(284, .72, [(4+18*j,12) for j in range(10)])
    motion = rng.normal(size=(284,6))
    w = lss_weights(task,motion)
    np.testing.assert_allclose(w @ task @ np.ones(10), 1, atol=1e-9)
    np.testing.assert_allclose(w @ motion, 0, atol=1e-9)
    try:
        lss_weights(task, motion*0)
    except ValueError:
        pass
    else:
        raise AssertionError("rank deficient input accepted")
    maps = (w @ rng.normal(size=(284,2*125))).reshape(10,2,5,5,5).swapaxes(0,1)
    features = dict(representations(maps, [2,2,2]))
    for key, value in features.items():
        if key not in ("raw","participant"):
            np.testing.assert_allclose(value.mean(1),0,atol=1e-10)
    np.testing.assert_allclose(np.einsum("i,riabc->rabc",np.arange(10),features["detrend"]),0,atol=1e-9)
    family = np.repeat(np.arange(10),40)
    y = np.tile(np.arange(5),80)
    data = rng.normal(size=(400,8))
    checked = 0
    for seed in range(20260824,20260829):
        seen = np.zeros(len(y),int)
        for tr,te in splits(family,5,seed):
            assert not set(family[tr]) & set(family[te])
            seen[te] += 1
            for a,b in splits(family[tr],4,seed):
                assert not set(family[tr[a]]) & set(family[tr[b]])
                checked += 1
            model = make_pipeline(StandardScaler(), SVC(kernel="linear",class_weight="balanced",C=.01))
            model.fit(data[tr],y[tr])
            assert model.predict(data[te]).shape == (len(te),)
        assert (seen == 1).all()
    Path("checks.json").write_text(json.dumps(dict(synthetic_only=True, hcp_subjects=0,
        inner_splits=checked, outer_splits=25, representations=list(features), passed=True),indent=2))


if __name__ == "__main__":
    smoke()

"""Use stage_run_variance.py to supply the archived loader and seeds."""
import json
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

# Kaggle body
def energy(a):
    return float(np.vdot(a, a))


def partition(x, y):
    order = y.reshape(372, 8).argsort(axis=1, kind="stable")
    cells = x[np.arange(372)[:, None], order].reshape(62, 6, 4, 2, -1)
    rc = cells.mean(3)
    pc = rc.mean(1, keepdims=True)
    run = rc.mean(2, keepdims=True)
    person = pc.mean(2, keepdims=True)
    movement = pc.mean(0, keepdims=True)
    grand = person.mean(0, keepdims=True)
    total = energy(x - grand.reshape(-1))
    terms = {
        "person": (61, 48 * energy(person - grand)),
        "run_in_person": (310, 8 * energy(run - person)),
        "movement": (3, 744 * energy(movement - grand)),
        "person_movement": (183, 12 * energy(pc - person - movement + grand)),
        "run_movement_in_person": (930, 2 * energy(rc - run - pc + person)),
        "repetition": (1488, energy(cells - rc[:, :, :, None, :])),
    }
    kept = energy(x - x.mean(1, keepdims=True))
    assert sum(df for df, ss in terms.values()) == len(y) - 1
    np.testing.assert_allclose(sum(ss for df, ss in terms.values()), total, rtol=1e-9)
    np.testing.assert_allclose(total - kept, terms["person"][1] + terms["run_in_person"][1],
                               rtol=1e-9)
    return dict(total=total, retained=kept / total, terms={
        k: dict(df=df, ss=ss, fraction=ss / total, ms=ss / df)
        for k, (df, ss) in terms.items()})


def scale(train):
    sd = train.std(0, dtype=float)
    sd[sd < 1e-8] = 1
    return sd.astype(np.float32)


def evaluate(data, y, name, raw, translated):
    x = data.reshape(len(y), -1).astype(np.float32)
    answers = np.full((5, len(y)), -1)
    for i, seed in enumerate(seeds):
        people = np.random.default_rng(seed).permutation(62)
        for j in range(6):
            test = np.isin(np.arange(len(y)) // 48, people[j::6])
            train = x[~test]
            mu = train.mean(0, dtype=float).astype(np.float32)
            sd = scale(raw[~test] if name == "fixed_scale" else train)
            z = ((x - mu) / sd).astype(float)
            a = z[~test]
            model = SVC(C=1e-4, kernel="precomputed", random_state=0)
            model.fit(a @ a.T, y[~test])
            answers[i, test] = model.decision_function(z[test] @ a.T).argmax(1)
            if name == "raw":
                # Restoring the training mean cancels the scaler's subtraction.
                b = translated["maps"][test] / sd
                translated["answers"][i, test] = model.decision_function(b @ a.T).argmax(1)
        print(name, seed, flush=True)
    assert (answers >= 0).all()
    return (answers == y).astype(int)


def main():
    x, y, _ = load()
    report = dict(variance=partition(x, y), seeds=seeds, participants=62, events=len(y))
    run = x.mean(1, keepdims=True)
    person = run.reshape(62, 6, 1, -1).mean(1).repeat(6, axis=0)
    full = x - run
    raw = x.reshape(len(y), -1).astype(np.float32)
    translated = dict(maps=full.reshape(raw.shape).astype(np.float32),
                      answers=np.full((5, len(y)), -1))
    acc = {}
    for name, data, ref in [("raw", x, .2647), ("full", full, .7780)]:
        acc[name] = evaluate(data, y, name, raw, translated)
        print(name, acc[name].mean(), flush=True)
        assert abs(acc[name].mean() - ref) < .0002
    assert (translated["answers"] >= 0).all()
    acc["translate"] = (translated["answers"] == y).astype(int)
    for name, data in [("person", x - person), ("departure", full + person),
                       ("fixed_scale", full)]:
        acc[name] = evaluate(data, y, name, raw, translated)
    weights = np.random.default_rng(20261221).multinomial(62, np.ones(62)/62, 20000)/62

    def summarize(a):
        p = a.reshape(5, 62, 48).mean((0, 2))
        return dict(mean=float(p.mean()), arms=float(a[:, y >= 2].mean()),
                    seed=a.mean(1).tolist(), ci=np.quantile(weights @ p, [.025, .975]).tolist())

    report["scores"] = {k: summarize(v) for k, v in acc.items()}
    pairs = [("full", "raw"), ("person", "raw"), ("departure", "raw"),
             ("full", "person"), ("full", "departure"), ("translate", "raw"),
             ("fixed_scale", "translate"), ("full", "fixed_scale")]
    report["changes"] = {a + "_minus_" + b: summarize(acc[a] - acc[b]) for a, b in pairs}
    report["interaction"] = summarize(acc["full"] - acc["person"] - acc["departure"] + acc["raw"])
    Path("variance.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

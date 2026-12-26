"""Use with private v7 definitions. No individual predictions are written."""
from threadpoolctl import threadpool_limits


def select_cost(x, y, train):
    scores = {}
    for fold in np.split(train, 4):
        inner = train[~np.isin(train, fold)]
        for c, p in fit_predict(x, y, inner, fold):
            scores[c] = scores.get(c, 0) + int((p == y).sum())
    return max(scores, key=scores.get)


def hcp_scale(values):
    train, test = partition(len(values["raw"]))
    assert not np.intersect1d(train, test).size
    acc, costs, ratios, mismatch = {}, [], [], []
    for src in (0, 1):
        dst = 1 - src
        inputs, cs = [], []
        for k in ("raw", "run"):
            x = values[k]
            cs.append(select_cost(x[:, src], Y[src], train))
            inputs.append((x[train, src].reshape(600, -1), x[test, dst].reshape(400, -1)))
        pred, ratio = compare(*inputs, np.tile(Y[src], 60), cs, hcp=True)
        costs.append(cs)
        ratios.append(ratio)
        mismatch.append(int((pred["global"] != pred["cost"]).sum()))
        for name, p in pred.items():
            acc.setdefault(name, []).append(p.reshape(40, 10) == Y[dst])
    acc = {k: np.stack(v) for k, v in acc.items()}
    for k, expected in (("raw", [304, 298]), ("voxel", [332, 334])):
        np.testing.assert_array_equal(acc[k].sum((1, 2)), expected)
    return dict(aggregate(acc), costs=costs, cost_multipliers=ratios, disagreements=mismatch,
                participants=100, held_out=40, directions=["LR to RL", "RL to LR"])


def run_scale(ids, fetch):
    assert len(ids) == len(set(ids)) == 100
    values = {"raw": [], "run": []}
    with threadpool_limits(2):
        for i, subject in enumerate(sorted(ids), 1):
            record = fetch(subject)
            if not isinstance(record, list) or len(record) != 2:
                report = record if isinstance(record, dict) else {}
                stage = report.get("status")
                if stage not in {"attach_hcp_secrets", "checking_motor_objects", "unexpected_size",
                                 "fetching", "integrity_error", "checking_geometry_and_design"}:
                    stage = "invalid_response"
                problem = report.get("problem", "")
                if not problem.isalpha() or not problem.endswith("Error"):
                    problem = "unspecified"
                http = report.get("http")
                code = http if isinstance(http, int) and 100 <= http <= 599 else 0
                raise RuntimeError(f"HCP input gate failed at position {i}: {stage} {code} {problem}")
            for k in values:
                values[k].append(np.stack([r[k] for r in record]))
            if not i % 5:
                print("features_ready", i, flush=True)
        result = hcp_scale({k: np.stack(v) for k, v in values.items()})
        Path("scale_hcp.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print("HCP controls verified", flush=True)

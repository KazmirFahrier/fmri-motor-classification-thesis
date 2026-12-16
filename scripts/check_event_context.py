"""Check the downloaded aggregate without fitting a classifier."""
import json
import math
import sys
from pathlib import Path
from statistics import mean


def verify(row, n=5):
    point = row["mean"]
    assert len(row["seed"]) == n and len(row["position"]) == 8
    for k in ("seed", "position"):
        assert math.isclose(mean(row[k]), point, abs_tol=1e-10)
    assert row["ci"][0] <= point <= row["ci"][1]


def check(result):
    assert [result[k] for k in ("subjects", "runs", "events")] == [62,372,2976]
    assert result["seeds"] == [11,23,37,51,71]
    assert abs(mean(result["folds"]["detrend"]) - .8098) < .0002
    names = ["event","prefix","full","detrend","counts"]
    for name in names:
        row = result["scores"][name]
        verify(row)
        if name != "counts":
            folds = result["folds"][name]
            assert len(folds) == 30
            for i, score in enumerate(row["seed"]):
                weighted = sum(v*n for v,n in zip(folds[6*i:6*i+6], [11,11,10,10,10,10])) / 62
                assert math.isclose(score, weighted, abs_tol=1e-10)
    for a,b in zip(names,names[1:]):
        row = result["differences"][b+"_minus_"+a]
        verify(row)
        delta = result["scores"][b]["mean"] - result["scores"][a]["mean"]
        assert math.isclose(delta, row["mean"], abs_tol=1e-10)
        assert math.isclose(delta * 2976 * 5, row["fixes"] - row["losses"], abs_tol=1e-8)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check(json.loads(Path(sys.argv[1]).read_text()))
    print("Matched event context checks passed")

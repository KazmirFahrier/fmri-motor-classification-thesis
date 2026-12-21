"""Verify the aggregate decomposition and compare all seeds with archived scores."""
import json
from math import isclose
from pathlib import Path
from statistics import mean

folder = Path(__file__).resolve().parents[1] / "findings_2026-08-18_interpretation/experiments"
data = json.loads((folder / "run_variance.results.json").read_text())
old = json.loads((folder / "event_context.results.json").read_text())
assert data["participants"] == 62 and data["events"] == 2976
assert data["seeds"] == old["seeds"]
v = data["variance"]
terms = v["terms"]
assert sum(t["df"] for t in terms.values()) == 2975
assert isclose(sum(t["ss"] for t in terms.values()), v["total"])
for t in terms.values():
    assert t["ss"] >= 0 and isclose(t["fraction"], t["ss"] / v["total"])
    assert isclose(t["ms"] * t["df"], t["ss"])
assert isclose(v["retained"] + terms["person"]["fraction"] + terms["run_in_person"]["fraction"], 1)
scores = data["scores"]
for new, ref in [("raw", "event"), ("full", "full")]:
    assert scores[new]["seed"] == old["scores"][ref]["seed"]
for row in [*scores.values(), *data["changes"].values(), data["interaction"]]:
    assert len(row["seed"]) == 5 and isclose(mean(row["seed"]), row["mean"], abs_tol=1e-12)
    assert row["ci"][0] <= row["mean"] <= row["ci"][1]
for key, row in data["changes"].items():
    a, b = key.split("_minus_")
    for measure in ("mean", "arms"):
        assert isclose(row[measure], scores[a][measure] - scores[b][measure], abs_tol=1e-12)
assert isclose(data["interaction"]["mean"], data["changes"]["full_minus_person"]["mean"]
               - data["changes"]["departure_minus_raw"]["mean"], abs_tol=1e-12)
print("Verified variance closure, archived seed accuracies and paired contrasts.")

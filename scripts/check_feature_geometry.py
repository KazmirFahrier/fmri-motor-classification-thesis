"""Audit the two aggregate Kaggle reports without participant data."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "findings_2026-08-18_interpretation/experiments"


def close(x, y):
    if not isclose(x, y, rel_tol=1e-7, abs_tol=1e-10):
        raise ValueError((x, y))


def audit(cohort, count, repeats, cost):
    result = json.loads((ROOT / f"geometry_{cohort}.results.json").read_text())
    prior = json.loads((ROOT / f"scale_{cohort}.results.json").read_text())
    key = "directions" if cohort == "hcp" else "seeds"
    assert result[key] == prior[key] and result["participants"] == prior["participants"]
    assert result["grid"] == [.001, .01, .1, 1., 10., 100., 1000.]
    assert len(result["fits"]) == len(prior["cost_multipliers"]) == count
    for name, original in prior["scores"].items():
        assert result["scores"][name]["repeats"] == original["repeats"]
    var = result["variance"]
    fractions = var.get("fractions") or {k: v["fraction"] for k, v in var["terms"].items()}
    assert len(fractions) == 6 and min(fractions.values()) >= 0
    close(sum(fractions.values()), 1)
    if cohort == "hcp":
        assert var["shape"] == [100, 2, 10, 35557] and result["held_out"] == 40
    else:
        close(var["retained"], 1 - fractions["person"] - fractions["run_in_person"])
    print(cohort, "variance fractions", fractions)
    for row, ratio in zip(result["fits"], prior["cost_multipliers"]):
        close(row["multiplier"], ratio)
        close(row["retained"], row["fixed"]["energy"] / row["raw"]["energy"])
        close(row["voxel"]["energy"], ratio * row["fixed"]["energy"])
        for name in ("raw", "fixed", "voxel"):
            arm = row[name]
            close(arm["original_normalized_C"], cost * arm["energy"])
            assert 0 < arm["top1"] <= arm["top10"] <= 1
            assert 0 < arm["relative_pr"] <= 1 and arm["participation"] <= arm["entropy_rank"]
            spectrum = [v for k, v in sorted(arm["cumulative"].items(), key=lambda p: float(p[0]))]
            assert spectrum == sorted(spectrum)
            close(spectrum[-1], 1)
            assert len(arm["support"]) == 7 and all(0 < s <= 1 for s in arm["support"])
    for arm in ("raw", "fixed", "voxel"):
        print(arm, {k: mean(r[arm][k] for r in result["fits"]) for k in
                    ("energy", "original_normalized_C", "top10", "participation", "rank90")})
    for level in result["grid"]:
        row = result["curves"][str(level)]
        scores = row["scores"]
        for k, v in {**scores, **{k: row[k] for k in ("voxel_minus_fixed", "fixed_minus_raw")}}.items():
            assert len(v["repeats"]) == repeats and all(isfinite(x) for x in v["ci"])
            close(mean(v["repeats"]), v["mean"])
            if "_minus_" in k:
                a, b = k.split("_minus_")
                for i, delta in enumerate(v["repeats"]):
                    close(scores[a]["repeats"][i] - scores[b]["repeats"][i], delta)
        print(level, [round(scores[k]["mean"] * 100, 4) for k in ("raw", "fixed", "voxel")])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization")
    audit("discovery", 30, 5, .0001)
    audit("hcp", 2, 2, .01)

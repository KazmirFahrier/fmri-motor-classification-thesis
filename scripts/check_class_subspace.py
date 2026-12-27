"""Verify aggregate rank partitions, prior scores and paired contrasts."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "findings_2026-08-18_interpretation/experiments"
BANDS = ("pc1_10", "pc11_50", "pc51_200", "pc201_end")


def close(x, y):
    if not isclose(x, y, abs_tol=1e-9):
        raise ValueError((x, y))


def check(cohort, fits, repeats):
    data, previous = [json.loads((ROOT / f"{name}_{cohort}.results.json").read_text())
                      for name in ("subspace", "geometry")]
    assert len(data["fits"]) == fits
    key = "directions" if cohort == "hcp" else "seeds"
    assert data[key] == previous[key] and data["participants"] == previous["participants"]
    for name, row in previous["scores"].items():
        assert data["scores"][name]["repeats"] == row["repeats"]
    scores = data["bands"]

    def verify(row, expected):
        assert len(row["repeats"]) == len(expected) == repeats
        for observed, target in zip(row["repeats"], expected):
            close(observed, target)
        close(mean(expected), row["mean"])
        assert all(map(isfinite, row["ci"])) and row["ci"][0] <= row["ci"][1]

    for arm in ("fixed", "voxel"):
        verify(scores["full"][arm], previous["curves"]["1.0"]["scores"][arm]["repeats"])
        for fit in data["fits"]:
            bands = fit[arm]
            assert [bands[b]["components"] for b in BANDS[:3]] == [10, 40, 150]
            for metric in ("energy", "training_share", "signed_share", "alignment", "components"):
                values = [bands[b][metric] for b in BANDS]
                close(sum(values[:2]), bands["first50"][metric])
                close(sum(values[2:]), bands["after50"][metric])
                if metric not in ("alignment", "components"):
                    close(sum(values), 1)
            assert .5 <= bands["leading50"]["energy"] <= bands["leading90"]["energy"]
            assert bands["leading90"]["energy"] >= .9
        for part in ("first50", "after50"):
            verify(data["ablations"][arm + "_full_minus_" + part],
                   [a-b for a, b in zip(scores["full"][arm]["repeats"], scores[part][arm]["repeats"])])
    for name, row in scores.items():
        for arm in ("fixed", "voxel"):
            verify(row[arm], row[arm]["repeats"])
        verify(row["voxel_minus_fixed"],
               [a-b for a, b in zip(row["voxel"]["repeats"], row["fixed"]["repeats"])])
        print(cohort, name, *(round(100 * row[k]["mean"], 3)
                               for k in ("fixed", "voxel", "voxel_minus_fixed")))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check("discovery", 30, 5)
    check("hcp", 2, 2)

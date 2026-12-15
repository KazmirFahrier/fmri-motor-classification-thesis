"""Format aggregate Kaggle results without fitting or recomputing inference."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "findings_2026-08-18_interpretation/experiments"
TABLE = ROOT / "manuscript/tables/personalized_validation.md"


def render(data, previous):
    if (data["stage"] != "complete" or sorted(data["folds"]) != list(range(30))
            or not data["independent_decisions_verified"] or previous["stage"] != "complete"):
        raise ValueError("Incomplete replay")
    lines = [
        "# Personalized complete run results",
        "",
        "All 62 participants. Scores pool five seeds on 2,976 events. Intervals",
        "resample participants. Losses count decisions correct under D5 but",
        "wrong under the indicated model, not unique participants or events.",
        "",
        "| Model | Accuracy (95% interval) | Arm accuracy | Run six | Macro F1 | MCC | Losses |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label, prior in [
        ("D5", "Original D5", "original"),
        ("specialist", "Frozen specialist", "frozen"),
        ("joint", "Joint", "joint"),
        ("veto", "Regional veto", "veto"),
    ]:
        model = data["models"][key]
        old = previous["results"][prior]["vs_D5"]["overall"]
        metrics = model["metrics"]
        acc = metrics["overall"]["mean"]
        matrix = model["confusion"]
        if (abs(acc - old["accuracy"]["mean"]) > 1e-10 or len(matrix) != 4
                or any(len(row) != 4 or sum(row) != 3720 for row in matrix)
                or round(acc * 14880) != sum(row[i] for i, row in enumerate(matrix))):
            raise ValueError(f"Inconsistent replay for {key}")
        if key in ("joint", "veto"):
            pair = data["comparisons"][key + "_vs_D5"]["overall"]
            if (pair["fixed"], pair["lost"]) != (old["fixed"], old["lost"]):
                raise ValueError(f"Inconsistent change counts for {key}")
        lo, hi = metrics["overall"]["ci"]
        lines.append(
            f"| {label} | {acc:.2%} [{lo:.2%}, {hi:.2%}] | {metrics['arms']['mean']:.2%} "
            f"| {metrics['last']['mean']:.2%} | {model['macro_f1']:.4f} "
            f"| {model['mcc']:.4f} | {old['lost']} |"
        )
    lines += ["", "Only run six uses exclusively earlier calibration labels. Neither",
              "candidate has been evaluated on an independent cohort.",
              "[Audit and limitations](../../docs/JOINT_VALIDATION.md)."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    TABLE.write_text(render(json.loads((RESULTS / "joint_validation.results.json").read_text()),
                            json.loads((RESULTS / "joint.results.json").read_text())))

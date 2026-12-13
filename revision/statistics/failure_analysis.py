from pathlib import Path
import pandas as pd

ROOT = Path("revision/evaluation/test")
OUT = Path("revision/statistics/failures")
OUT.mkdir(parents=True, exist_ok=True)

names = {
    0: "glioma",
    1: "meningioma",
    2: "pituitary",
    3: "no_tumor"
}

rows = []

for p in sorted(ROOT.glob("*/per_image.csv")):
    if not (p.parent / "summary.json").exists():
        continue

    d = pd.read_csv(p)
    run = p.parent.name

    r = {"experiment": run}

    if "pred_class" in d.columns:
        errors = d[d.pred_class != d.label].copy()

        errors["actual"] = errors.label.map(names)
        errors["predicted"] = errors.pred_class.map(names)

        errors.to_csv(
            OUT / f"{run}_classification_errors.csv",
            index=False
        )

        r["classification_errors"] = len(errors)

        r["tumor_as_no_tumor"] = int(
            ((d.label != 3) &
             (d.pred_class == 3)).sum()
        )

        r["no_tumor_as_tumor"] = int(
            ((d.label == 3) &
             (d.pred_class != 3)).sum()
        )

    if "dice" in d.columns:
        pos = d[d.label != 3].copy()

        pos.sort_values("dice").head(20).to_csv(
            OUT / f"{run}_worst_segmentation.csv",
            index=False
        )

        r["tumor_images"] = len(pos)
        r["dice_below_0.5"] = int((pos.dice < .5).sum())
        r["dice_below_0.8"] = int((pos.dice < .8).sum())
        r["dice_zero"] = int((pos.dice == 0).sum())

        r["median_dice"] = pos.dice.median()

        r["empty_prediction_on_tumor"] = int(
            (pos.pred_pixels == 0).sum()
        )

        r["false_positive_no_tumor"] = int(
            ((d.label == 3) &
             (d.pred_pixels > 0)).sum()
        )

    rows.append(r)

result = pd.DataFrame(rows)

result.to_csv(
    OUT / "failure_summary.csv",
    index=False
)

print(result.to_string(index=False))
print("\nFailure analysis saved.")

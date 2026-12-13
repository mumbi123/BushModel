from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("revision/evaluation/test")
OUT = Path("revision/statistics")

N_BOOT = 10000
SEED = 42

manifest = pd.read_csv("revision/splits/brisc_test.csv")

assert manifest.path.is_unique
assert len(manifest) == 992

def bootstrap_ci(values, groups):
    df = pd.DataFrame({
        "value": values,
        "group": groups
    }).dropna()

    grouped = df.groupby("group")["value"].agg(
        ["sum", "count"]
    )

    sums = grouped["sum"].to_numpy()
    counts = grouped["count"].to_numpy()

    n = len(grouped)
    rng = np.random.default_rng(SEED)
    results = []

    for start in range(0, N_BOOT, 250):
        k = min(250, N_BOOT - start)
        idx = rng.integers(0, n, size=(k, n))

        means = (
            sums[idx].sum(axis=1) /
            counts[idx].sum(axis=1)
        )
        results.extend(means)

    lo, hi = np.percentile(results, [2.5, 97.5])

    return {
        "n_images": len(df),
        "n_groups": n,
        "mean": df.value.mean(),
        "ci_lower": lo,
        "ci_upper": hi
    }

rows = []

for p in sorted(ROOT.glob("*/per_image.csv")):
    d = pd.read_csv(p)

    assert d.path.is_unique
    assert set(d.path) == set(manifest.path)

    check = d.merge(
        manifest[["path", "label", "group_id"]],
        on="path",
        suffixes=("", "_manifest"),
        validate="one_to_one"
    )

    assert (check.label == check.label_manifest).all()
    assert (check.group_id == check.group_id_manifest).all()

    metrics = {}

    for metric in ["dice", "iou"]:
        if metric in d.columns and d[metric].notna().any():
            positive = d.label != 3

            assert d.loc[positive, metric].notna().all()

            metrics[metric] = d.loc[positive, metric]

    if 'pred_class' in d.columns and d.pred_class.notna().any():
        assert d.pred_class.notna().all()

        metrics["accuracy"] = (
            d.pred_class == d.label
        ).astype(float)

    if 'pred_pixels' in d.columns and d.pred_pixels.notna().any():
        neg = d.label == 3
        assert d.loc[neg, "pred_pixels"].notna().all()

        metrics["no_tumor_false_positive"] = (
            d.loc[neg, "pred_pixels"] > 0
        ).astype(float)

    for metric, values in metrics.items():
        r = bootstrap_ci(
            values,
            d.loc[values.index, "group_id"]
        )

        rows.append({
            "experiment": p.parent.name,
            "metric": metric,
            **r
        })

result = pd.DataFrame(rows)

result.to_csv(
    OUT / "bootstrap_confidence_intervals.csv",
    index=False
)

display = result.copy()

for c in ["mean", "ci_lower", "ci_upper"]:
    display[c] = (display[c] * 100).round(4)

print(display.to_string(index=False))
print("\nSaved bootstrap confidence intervals.")

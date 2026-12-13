from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("revision/evaluation/test")
OUT = Path("revision/statistics")
N_BOOT = 10000
SEED = 42

comparisons = [
    (
        "Dual_vs_seg_only",
        "dual_seed42_best",
        "seg_seed42_best",
        ["dice", "iou"]
    ),
    (
        "Dual_vs_cls_only",
        "dual_seed42_best",
        "cls_seed42_best",
        ["accuracy"]
    ),
    (
        "Progressive_vs_no_progressive",
        "dual_seed42_bs4-4-4_best",
        "dual_seed42_no_progressive_bs4-4-4_best",
        ["dice", "iou", "accuracy"]
    ),
    (
        "Dual_vs_shared",
        "dual_seed42_no_progressive_bs4-4-4_best",
        "shared_dual_seed42_no_progressive_bs4-4-4_best",
        ["dice", "iou", "accuracy"]
    ),
    (
        "CBAM_vs_no_CBAM",
        "dual_seed42_bs4-4-4_best",
        "no_cbam_dual_seed42_bs4-4-4_best",
        ["dice", "iou", "accuracy"]
    )
]

def load(name):
    d = pd.read_csv(ROOT / name / "per_image.csv")

    assert d.path.is_unique
    assert len(d) == 992

    if "pred_class" in d.columns:
        assert d.pred_class.notna().all()

        d["accuracy"] = (
            d.pred_class == d.label
        ).astype(float)

    return d

def paired_stats(difference, groups):

    d = pd.DataFrame({
        "difference": difference,
        "group": groups
    })

    assert d.difference.notna().all()

    g = d.groupby("group").difference.agg(
        ["sum", "count"]
    )

    sums = g["sum"].to_numpy()
    counts = g["count"].to_numpy()

    n = len(g)
    observed = sums.sum() / counts.sum()

    rng = np.random.default_rng(SEED)

    bootstrap = []
    extreme = 0

    for start in range(0, N_BOOT, 250):

        k = min(250, N_BOOT - start)

        idx = rng.integers(0, n, size=(k, n))

        estimates = (
            sums[idx].sum(axis=1) /
            counts[idx].sum(axis=1)
        )

        bootstrap.extend(estimates)

        signs = rng.choice(
            [-1, 1],
            size=(k, n)
        )

        permuted = (
            (signs * sums).sum(axis=1) /
            counts.sum()
        )

        extreme += np.sum(
            np.abs(permuted) >= abs(observed) - 1e-12
        )

    lo, hi = np.percentile(
        bootstrap, [2.5, 97.5]
    )

    p = (extreme + 1) / (N_BOOT + 1)

    return {
        "n_images": len(d),
        "n_groups": n,
        "difference": observed,
        "ci_lower": lo,
        "ci_upper": hi,
        "p_value": p
    }

rows = []

for comparison, a, b, metrics in comparisons:

    if not (ROOT / a / "per_image.csv").exists():
        print("Pending:", a)
        continue

    if not (ROOT / b / "per_image.csv").exists():
        print("Pending:", b)
        continue

    da = load(a)
    db = load(b)

    assert set(da.path) == set(db.path)

    d = da.merge(
        db,
        on="path",
        suffixes=("_a", "_b"),
        validate="one_to_one"
    )

    assert (d.label_a == d.label_b).all()
    assert (d.group_id_a == d.group_id_b).all()

    for metric in metrics:

        subset = d.copy()

        if metric in ["dice", "iou"]:
            subset = subset[subset.label_a != 3]

        diff = (
            subset[f"{metric}_a"] -
            subset[f"{metric}_b"]
        )

        result = paired_stats(
            diff,
            subset.group_id_a
        )

        rows.append({
            "comparison": comparison,
            "metric": metric,
            **result
        })

result = pd.DataFrame(rows)

# Holm correction across available comparisons.
p = result.p_value.to_numpy()
order = np.argsort(p)

adjusted = np.empty(len(p))
running = 0.0

for rank, idx in enumerate(order):
    running = max(
        running,
        min(1.0, (len(p) - rank) * p[idx])
    )

    adjusted[idx] = running

result["p_holm"] = adjusted

result["significant"] = (
    result.p_holm < 0.05
)

result.to_csv(
    OUT / "paired_comparisons.csv",
    index=False
)

display = result.copy()

for c in [
    "difference",
    "ci_lower",
    "ci_upper"
]:
    display[c] = (
        display[c] * 100
    ).round(4)

print(display.to_string(index=False))
print("\nSaved paired comparisons.")

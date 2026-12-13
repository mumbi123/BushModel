from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE = Path("/data/yahyaisaac/mml")
STAT = BASE / "revision/statistics"
OUT = BASE / "revision/manuscript_assets_2026-12-03/figures"

OUT.mkdir(parents=True, exist_ok=True)

DATE = "2026-12-03"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#35699A"
ORANGE = "#D28B45"
GRAY = "#8996A3"

def save(fig, name):
    for ext in ["png", "pdf"]:
        path = OUT / f"BushModel_{name}_{DATE}.{ext}"

        fig.savefig(
            path,
            dpi=350,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Saved:", path.name)

    plt.close(fig)

# ==================================================
# FIGURE 1: Test performance with 95% confidence intervals
# ==================================================

ci = pd.read_csv(
    STAT / "bootstrap_confidence_intervals.csv"
)

runs = {
    "dual_seed42_best": "Dual - seed 42",
    "dual_seed7_best": "Dual - seed 7",
    "dual_seed5_best": "Dual - seed 5",
    "seg_seed42_best": "Segmentation-only",
    "cls_seed42_best": "Classification-only",
    "dual_seed42_bs4-4-4_best": "Progressive BS4",
    "dual_seed42_no_progressive_bs4-4-4_best": "No progressive",
    "shared_dual_seed42_no_progressive_bs4-4-4_best": "Shared encoder",
    "no_cbam_dual_seed42_bs4-4-4_best": "No CBAM"
}

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5.5)
)

for ax, metric, title in zip(
    axes,
    ["dice", "iou", "accuracy"],
    ["Dice", "Foreground IoU", "Accuracy"]
):
    d = ci[
        (ci.metric == metric) &
        ci.experiment.isin(runs)
    ].copy()

    d["name"] = d.experiment.map(runs)

    d = d.sort_values("mean")

    y = np.arange(len(d))

    mean = d["mean"].to_numpy() * 100
    lo = d.ci_lower.to_numpy() * 100
    hi = d.ci_upper.to_numpy() * 100

    ax.errorbar(
        mean, y,
        xerr=[mean-lo, hi-mean],
        fmt="o",
        color=BLUE,
        capsize=4,
        linewidth=1.5
    )

    ax.set_yticks(y, d["name"])
    ax.set_xlabel(f"{title} (%)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=.2)

fig.tight_layout()

save(fig, "BRISC_Test_Performance_95CI")

# ==================================================
# FIGURE 2: Paired statistical comparisons
# ==================================================

d = pd.read_csv(
    STAT / "paired_comparisons.csv"
)

d["name"] = (
    d.comparison.str.replace("_", " ")
    + " - " + d.metric
)

fig, ax = plt.subplots(figsize=(10, 7))

y = np.arange(len(d))

mean = d.difference.to_numpy() * 100
lo = d.ci_lower.to_numpy() * 100
hi = d.ci_upper.to_numpy() * 100

ax.axvline(
    0, color="black",
    linestyle="--", linewidth=1
)

ax.errorbar(
    mean, y,
    xerr=[mean-lo, hi-mean],
    fmt="o",
    color=BLUE,
    capsize=4
)

ax.set_yticks(y, d["name"])
ax.invert_yaxis()

ax.set_xlabel("Paired difference (percentage points)")
ax.set_title("Paired performance differences with 95% CIs")
ax.grid(axis="x", alpha=.2)

fig.tight_layout()

save(fig, "Paired_Statistical_Comparisons")

# ==================================================
# FIGURE 3: Computational efficiency
# ==================================================

d = pd.read_csv(
    STAT / "benchmark/computational_efficiency.csv"
)

names = {
    "dual": "Dual encoder",
    "shared": "Shared encoder",
    "seg": "Segmentation-only",
    "cls": "Classification-only",
    "no_cbam": "No CBAM"
}

d["name"] = d.Model.map(names)

fig, axes = plt.subplots(
    2, 2, figsize=(12, 8)
)

metrics = [
    ("Params_M", "Parameters (million)"),
    ("GFLOPs", "GFLOPs per image"),
    ("Mean_ms", "Mean inference latency (ms)"),
    ("Images_sec", "Throughput (images/s)")
]

for ax, (column, title) in zip(
    axes.flat, metrics
):
    b = d.sort_values(column)

    colors = [
        BLUE if m == "dual" else GRAY
        for m in b.Model
    ]

    bars = ax.barh(
        b["name"], b[column],
        color=colors
    )

    ax.bar_label(
        bars, fmt="%.2f",
        padding=4, fontsize=9
    )

    ax.set_xlim(0, b[column].max() * 1.23)
    ax.set_xlabel(title)
    ax.grid(axis="x", alpha=.15)

fig.tight_layout()

save(fig, "Computational_Efficiency_Comparison")

# ==================================================
# FIGURE 4: Three-seed reproducibility
# ==================================================

seed_runs = [
    "dual_seed42_best",
    "dual_seed7_best",
    "dual_seed5_best"
]

metrics = ["dice", "iou", "accuracy"]

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

for ax, metric in zip(axes, metrics):

    values = [
        ci.loc[
            (ci.experiment == run) &
            (ci.metric == metric),
            "mean"
        ].iloc[0] * 100
        for run in seed_runs
    ]

    bars = ax.bar(
        ["42", "7", "5"],
        values,
        color=[BLUE, BLUE, ORANGE]
    )

    ax.bar_label(
        bars, fmt="%.2f",
        padding=3
    )

    ax.set_ylim(0, 110)
    ax.set_xlabel("Random seed")
    ax.set_ylabel("%")
    ax.set_title(metric.upper())

fig.tight_layout()

save(fig, "Three_Seed_Reproducibility")

print("\nAll four figures generated successfully.")

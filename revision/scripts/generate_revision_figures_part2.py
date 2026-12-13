import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE = Path("/data/yahyaisaac/mml")
EVAL = BASE / "revision/evaluation/test"
OUT = BASE / "revision/manuscript_assets_2026-12-03/figures"

OUT.mkdir(parents=True, exist_ok=True)

DATE = "2026-12-03"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#35699A"
GRAY = "#8996A3"
ORANGE = "#D28B45"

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

def summary(run):
    return json.loads(
        (EVAL / run / "summary.json").read_text()
    )

# ================================================
# FIGURE 5: Classification confusion matrices
# ================================================

runs = [
    ("dual_seed42_best", "Dual encoder - seed 42"),
    ("dual_seed7_best", "Dual encoder - seed 7"),
    ("dual_seed5_best", "Dual encoder - seed 5"),
    ("cls_seed42_best", "Classification-only"),
    ("shared_dual_seed42_no_progressive_bs4-4-4_best",
     "Shared encoder"),
    ("no_cbam_dual_seed42_bs4-4-4_best",
     "No CBAM")
]

classes = [
    "Glioma",
    "Meningioma",
    "Pituitary",
    "No tumor"
]

fig, axes = plt.subplots(
    2, 3, figsize=(14, 9)
)

for ax, (run, title) in zip(axes.flat, runs):

    d = summary(run)
    cm = np.array(d["confusion_matrix"])

    assert cm.shape == (4, 4)
    assert cm.sum() == 992

    ax.imshow(
        cm, cmap="Blues",
        vmin=0, vmax=300
    )

    for i in range(4):
        for j in range(4):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > 150
                else "black",
                fontsize=11
            )

    ax.set_xticks(
        range(4), classes,
        rotation=35, ha="right"
    )

    ax.set_yticks(range(4), classes)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    acc = d["accuracy"] * 100

    ax.set_title(
        f"{title}\nAccuracy: {acc:.2f}%"
    )

fig.tight_layout()

save(fig, "BRISC_Test_Classification_Confusion_Matrices")

# ================================================
# FIGURE 6: Controlled ablation study
# ================================================

pairs = [
    (
        "Progressive training",
        "dual_seed42_bs4-4-4_best",
        "dual_seed42_no_progressive_bs4-4-4_best",
        "Progressive",
        "No progressive"
    ),
    (
        "Encoder architecture",
        "dual_seed42_no_progressive_bs4-4-4_best",
        "shared_dual_seed42_no_progressive_bs4-4-4_best",
        "Dual",
        "Shared"
    ),
    (
        "CBAM attention",
        "dual_seed42_bs4-4-4_best",
        "no_cbam_dual_seed42_bs4-4-4_best",
        "With CBAM",
        "Without CBAM"
    )
]

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.8)
)

metrics = ["dice", "iou", "accuracy"]
labels = ["Dice", "IoU", "Accuracy"]

x = np.arange(3)
width = .34

for ax, (title, ra, rb, la, lb) in zip(
    axes, pairs
):
    a = summary(ra)
    b = summary(rb)

    va = [a[m] * 100 for m in metrics]
    vb = [b[m] * 100 for m in metrics]

    ba = ax.bar(
        x - width/2, va, width,
        color=BLUE, label=la
    )

    bb = ax.bar(
        x + width/2, vb, width,
        color=GRAY, label=lb
    )

    ax.bar_label(
        ba, fmt="%.2f",
        padding=3, fontsize=8
    )

    ax.bar_label(
        bb, fmt="%.2f",
        padding=3, fontsize=8
    )

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Performance (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower center")

fig.tight_layout()

save(fig, "Controlled_Ablation_Study")

# ================================================
# FIGURE 7: Corrected dataset distribution
# ================================================

rows = []

for split in ["train", "validation", "test"]:

    d = pd.read_csv(
        BASE / "revision/splits" /
        f"brisc_{split}.csv"
    )

    counts = d.label.value_counts()

    for label in range(4):
        rows.append({
            "split": split,
            "class": classes[label],
            "count": int(counts.get(label, 0))
        })

dist = pd.DataFrame(rows)

table = dist.pivot(
    index="split",
    columns="class",
    values="count"
).reindex(
    ["train", "validation", "test"]
)[classes]

fig, ax = plt.subplots(figsize=(9, 5))

table.plot(
    kind="bar",
    ax=ax,
    color=[
        "#35699A",
        "#D28B45",
        "#659B89",
        "#8996A3"
    ],
    width=.75
)

for container in ax.containers:
    ax.bar_label(
        container, padding=3,
        fontsize=9
    )

ax.set_xticklabels(
    ["Training", "Validation", "Test"],
    rotation=0
)

ax.set_ylabel("Number of images")
ax.set_xlabel("")
ax.set_title("Corrected BRISC dataset partitions")
ax.legend(title="Class")
ax.set_ylim(0, table.to_numpy().max() * 1.20)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()

save(fig, "Corrected_BRISC_Dataset_Distribution")

print("\nDataset distribution:")
print(table.to_string())

print("\nAll three additional figures generated.")

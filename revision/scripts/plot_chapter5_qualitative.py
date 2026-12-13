import sys
from pathlib import Path

# Reuse the verified evaluator's initialization.
# Stop before its original inference loop.
source = Path("evaluate_revision.py").read_text()
marker = "rows=d[['path','group_id','label']]"

if marker not in source:
    raise RuntimeError("Evaluator structure has changed.")

prefix = source.split(marker, 1)[0]

sys.argv = [
    "evaluate_revision.py",
    "--run", "dual_seed42",
    "--split", "validation",
    "--batch", "2"
]

exec(
    compile(prefix, "evaluate_revision.py", "exec"),
    globals()
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SAVE = BASE / "revision/manuscript_figures/Chapter5"
CACHE = SAVE / "qualitative_cache"
SAVE.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Glioma",
    "Meningioma",
    "Pituitary",
    "No Tumor"
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "figure.titlesize": 16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

assert len(d) == 730
assert mode == "dual"

# Load independent task-specific checkpoints.
seg.load_weights(str(run / "best_seg.weights.h5"))
cls.load_weights(str(run / "best_cls.weights.h5"))

print("Segmentation checkpoint loaded.")
print("Classification checkpoint loaded.")
print("Total samples:", len(d))

# ==========================================
# Inference: evaluate both tasks per batch
# ==========================================

results = []

for start in range(0, len(d), a.batch):

    stop = min(start + a.batch, len(d))

    items = [
        read_np(
            paths[i].encode(),
            masks[i].encode(),
            labels[i]
        )
        for i in range(start, stop)
    ]

    x = np.stack([t[0] for t in items])
    y = np.stack([t[1] for t in items]) > 0.5

    seg_prob = np.asarray(
        seg(x, training=False)[0]
    )

    cls_prob = np.asarray(
        cls(x, training=False)
    )

    assert np.isfinite(seg_prob).all()
    assert np.isfinite(cls_prob).all()

    binary = seg_prob >= 0.5

    for j, i in enumerate(range(start, stop)):

        image = np.squeeze(x[j])
        gt = np.squeeze(y[j]).astype(bool)
        pred = np.squeeze(binary[j]).astype(bool)

        assert image.shape == (512, 512)
        assert gt.shape == (512, 512)
        assert pred.shape == (512, 512)

        intersection = int((gt & pred).sum())
        gt_pixels = int(gt.sum())
        pred_pixels = int(pred.sum())
        union = int((gt | pred).sum())

        dice = (
            2 * intersection /
            max(gt_pixels + pred_pixels, 1)
            if gt_pixels > 0 else np.nan
        )

        iou = (
            intersection / max(union, 1)
            if gt_pixels > 0 else np.nan
        )

        true_class = int(d.iloc[i]["label"])
        pred_class = int(cls_prob[j].argmax())
        confidence = float(cls_prob[j].max())

        cache_path = CACHE / f"sample_{i:04d}.npz"

        np.savez_compressed(
            cache_path,
            image=image.astype(np.float32),
            gt=gt.astype(np.uint8),
            pred=pred.astype(np.uint8)
        )

        results.append({
            "index": i,
            "path": str(d.iloc[i]["path"]),
            "group_id": str(d.iloc[i]["group_id"]),
            "true_class": true_class,
            "pred_class": pred_class,
            "correct": true_class == pred_class,
            "confidence": confidence,
            "dice": dice,
            "iou": iou,
            "gt_pixels": gt_pixels,
            "pred_pixels": pred_pixels,
            "cache": str(cache_path)
        })

    if stop % 100 < a.batch or stop == len(d):
        print(
            f"Inference: {stop}/{len(d)}",
            flush=True
        )

df = pd.DataFrame(results)

df.to_csv(
    SAVE / "Chapter5_Section5.5_Per_Image_Results.csv",
    index=False
)

accuracy = float(df.correct.mean())

cm = confusion_matrix(
    df.true_class,
    df.pred_class,
    labels=[0, 1, 2, 3]
)

summary = {
    "seed": 42,
    "split": "validation",
    "seg_epoch": 164,
    "cls_epoch": 93,
    "threshold": 0.5,
    "total_images": len(df),
    "tumor_positive_masks": int(
        (df.gt_pixels > 0).sum()
    ),
    "mean_per_image_dice": float(df.dice.mean()),
    "mean_per_image_iou": float(df.iou.mean()),
    "accuracy": accuracy,
    "correct": int(df.correct.sum()),
    "incorrect": int((~df.correct).sum()),
    "confusion_matrix": cm.tolist()
}

(SAVE / "Chapter5_Section5.5_Summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nEVALUATION SUMMARY")
print(json.dumps(summary, indent=2))

# ==========================================
# Figure utilities
# ==========================================

selection_log = []

def save_figure(fig, filename):
    for extension in ["png", "pdf"]:
        path = SAVE / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Saved:", path)

    plt.close(fig)


def load_sample(row):
    with np.load(row["cache"]) as item:
        return (
            item["image"],
            item["gt"].astype(bool),
            item["pred"].astype(bool)
        )


def draw_sample(axes, row, show_headers=True):

    image, gt, pred = load_sample(row)

    headers = [
        "(a) Input MRI",
        "(b) Ground Truth",
        "(c) Predicted Mask",
        "(d) Overlay"
    ]

    axes[0].imshow(image, cmap="gray")

    axes[1].imshow(
        gt, cmap="gray",
        vmin=0, vmax=1
    )

    axes[2].imshow(
        pred, cmap="gray",
        vmin=0, vmax=1
    )

    axes[3].imshow(image, cmap="gray")

    # Cyan prediction fill.
    rgba = np.zeros((512, 512, 4))

    rgba[pred] = [0.0, 0.85, 1.0, 0.40]

    axes[3].imshow(rgba)

    # Yellow ground-truth boundary.
    if gt.any() and not gt.all():
        axes[3].contour(
            gt.astype(float),
            levels=[0.5],
            colors=["#FFD700"],
            linewidths=1.0
        )

    for ax, header in zip(axes, headers):
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        if show_headers:
            ax.set_title(
                header,
                fontweight="bold"
            )

    true_name = CLASSES[int(row.true_class)]
    pred_name = CLASSES[int(row.pred_class)]

    axes[0].set_ylabel(
        true_name,
        fontweight="bold"
    )

    axes[2].set_xlabel(
        f"DSC: {row.dice*100:.2f}%\n"
        f"IoU: {row.iou*100:.2f}%"
    )

    axes[3].set_xlabel(
        f"Pred: {pred_name}\n"
        f"Confidence: {row.confidence*100:.2f}%"
    )


def make_grid(rows, title, filename):

    rows = list(rows)

    if not rows:
        raise RuntimeError(
            f"No eligible samples for {filename}"
        )

    fig, axes = plt.subplots(
        len(rows), 4,
        figsize=(12, 3.2 * len(rows) + 0.6),
        squeeze=False,
        constrained_layout=True
    )

    for i, row in enumerate(rows):

        draw_sample(
            axes[i],
            row,
            show_headers=(i == 0)
        )

        selection_log.append({
            "figure": filename,
            "index": int(row["index"]),
            "path": row["path"],
            "true_class": CLASSES[int(row.true_class)],
            "pred_class": CLASSES[int(row.pred_class)],
            "dice": float(row.dice),
            "iou": float(row.iou),
            "confidence": float(row.confidence)
        })

    fig.suptitle(title, fontweight="bold")

    save_figure(fig, filename)


def class_samples(label):

    eligible = df[
        (df.true_class == label) &
        (df.gt_pixels > 0) &
        (df.correct)
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            f"No correctly classified samples: {label}"
        )

    return eligible.sort_values(
        ["dice", "index"]
    )


def nearest_quantile(samples, quantile):

    target = samples.dice.quantile(quantile)

    return samples.assign(
        distance=(samples.dice - target).abs()
    ).sort_values(
        ["distance", "index"]
    ).iloc[0]


# ==========================================
# Figure 5: Representative segmentation
# Select a median-Dice case from each class
# ==========================================

representative = [
    nearest_quantile(class_samples(label), 0.5)
    for label in range(3)
]

make_grid(
    representative,
    "Representative Segmentation Results",
    "Chapter5_Section5.5_Figure5_Representative_Segmentation"
)


# ==========================================
# Figure 6: Per-class segmentation grid
# Select cases near the 25th, 50th and 75th
# percentiles within each tumor class.
# ==========================================

grid_rows = []

for label in range(3):

    samples = class_samples(label)

    selected = []

    for q in [0.25, 0.50, 0.75]:

        available = samples[
            ~samples["index"].isin(selected)
        ]

        if available.empty:
            break

        target = samples.dice.quantile(q)

        row = available.assign(
            distance=(available.dice - target).abs()
        ).sort_values(
            ["distance", "index"]
        ).iloc[0]

        grid_rows.append(row)
        selected.append(int(row["index"]))

make_grid(
    grid_rows,
    "Per-Class Segmentation Results",
    "Chapter5_Section5.5_Figure6_Per_Class_Segmentation"
)


# ==========================================
# Figure 7: Challenging segmentation cases
# ==========================================

tumors = df[
    (df.gt_pixels > 0) &
    (df.correct)
].copy()

failure_types = [
    (
        "Empty prediction",
        tumors[tumors.pred_pixels == 0]
    ),
    (
        "Incorrect localization",
        tumors[
            (tumors.dice == 0) &
            (tumors.pred_pixels > 0)
        ]
    ),
    (
        "Incomplete or inaccurate segmentation",
        tumors[
            (tumors.dice > 0) &
            (tumors.dice < 0.5)
        ]
    )
]

failure_rows = []

for failure_name, candidates in failure_types:

    if candidates.empty:
        print(
            "No eligible example:",
            failure_name
        )
        continue

    if failure_name == \
            "Incomplete or inaccurate segmentation":

        row = nearest_quantile(candidates, 0.5)

    else:
        row = candidates.sort_values(
            "index"
        ).iloc[0]

    failure_rows.append(row)

    print(
        "Selected failure:",
        failure_name,
        "Sample:", int(row["index"]),
        "DSC:", row.dice
    )

if failure_rows:

    make_grid(
        failure_rows,
        "Challenging Segmentation Cases",
        "Chapter5_Section5.5_Figure7_Challenging_Cases"
    )

else:
    print("Figure 7 skipped: no eligible failure cases.")


# ==========================================
# Figures 8-10: Individual tumor examples
# Select correctly classified examples near
# the 90th percentile of class-specific DSC.
# ==========================================

for label, fig_number in [(0, 8), (1, 9), (2, 10)]:

    name = CLASSES[label]

    row = nearest_quantile(
        class_samples(label),
        0.90
    )

    make_grid(
        [row],
        f"{name} Segmentation",
        f"Chapter5_Section5.5_Figure{fig_number}_{name}"
    )


# ==========================================
# Figure 11: Confusion matrix
# ==========================================

fig, ax = plt.subplots(
    figsize=(7.5, 6.5),
    constrained_layout=True
)

im = ax.imshow(
    cm,
    cmap="Blues",
    vmin=0
)

ax.set_xticks(range(4))
ax.set_yticks(range(4))

ax.set_xticklabels(
    CLASSES,
    rotation=30,
    ha="right"
)

ax.set_yticklabels(CLASSES)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("True Class")

ax.set_title(
    "BushModel v10 Confusion Matrix (Seed 42)",
    fontweight="bold",
    pad=15
)

for i in range(4):
    for j in range(4):

        ax.text(
            j, i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=(
                "white"
                if cm[i, j] > cm.max() / 2
                else "black"
            )
        )

fig.colorbar(
    im,
    ax=ax,
    fraction=0.046,
    pad=0.04,
    label="Number of Images"
)

fig.supxlabel(
    f"Accuracy: {accuracy*100:.2f}% | "
    f"Correct: {int(df.correct.sum())}/{len(df)}",
    fontsize=11
)

save_figure(
    fig,
    "Chapter5_Section5.5_Figure11_Confusion_Matrix"
)

pd.DataFrame(
    cm,
    index=CLASSES,
    columns=CLASSES
).to_csv(
    SAVE / "Chapter5_Section5.5_Confusion_Matrix.csv"
)

pd.DataFrame(selection_log).to_csv(
    SAVE / "Chapter5_Section5.5_Selected_Examples.csv",
    index=False
)

print("\nALL QUALITATIVE FIGURES FINISHED")
print("Output directory:", SAVE)


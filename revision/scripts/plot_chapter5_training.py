import re
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGS = Path("revision/logs")
OUTPUT = Path("revision/output")
SAVE = Path("revision/manuscript_figures/Chapter5")
SAVE.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.titlesize": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "dice": "#0072B2",
    "iou": "#009E73",
    "accuracy": "#D55E00",
    "loss": "#7B3294",
    "42": "#0072B2",
    "5": "#D55E00",
    "7": "#009E73",
}

NUMBER = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

METRIC_RE = re.compile(
    r"\b(val_[A-Za-z0-9_]+):\s*(" + NUMBER + r")"
)

EPOCH_RE = re.compile(
    r"\bEpoch\s+(\d+)\s*/\s*(\d+)"
)

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def parse_log(filename):
    path = LOGS / filename
    if not path.exists():
        raise FileNotFoundError(path)

    text = ANSI_RE.sub(
        "", path.read_text(errors="ignore")
    )

    rows = []
    current_epoch = None
    current_metrics = None
    offset = 0
    previous_raw = None
    previous_global = 0

    def flush():
        if current_epoch is not None and current_metrics:
            rows.append({
                "epoch": current_epoch,
                **current_metrics
            })

    for line in text.splitlines():

        match = EPOCH_RE.search(line)

        if match:
            raw_epoch = int(match.group(1))

            flush()

            if (
                previous_raw is not None
                and raw_epoch < previous_raw
            ):
                offset = previous_global

            current_epoch = raw_epoch + offset
            previous_raw = raw_epoch
            previous_global = current_epoch
            current_metrics = None

        metrics = {
            key: float(value)
            for key, value in METRIC_RE.findall(line)
        }

        if "val_dice" not in metrics:
            continue

        if "val_fg_iou" not in metrics:
            continue

        if not (
            0 <= metrics["val_dice"] <= 1
            and 0 <= metrics["val_fg_iou"] <= 1
        ):
            continue

        current_metrics = metrics

    flush()

    unique = {
        row["epoch"]: row
        for row in rows
    }

    return [
        unique[e] for e in sorted(unique)
    ]


def load_seed5():
    before = LOGS / "dual_seed5_before_resume.log"
    resume = LOGS / "dual_seed5_resume.log"

    if before.exists() and resume.exists():
        first = [
            r for r in parse_log(before.name)
            if r["epoch"] <= 95
        ]

        second = parse_log(resume.name)

        if not first or not second:
            raise RuntimeError(
                "Seed 5 resume history could not be parsed."
            )

        if second[0]["epoch"] == 1:
            second = [
                {**r, "epoch": r["epoch"] + 95}
                for r in second
            ]

        merged = {
            r["epoch"]: r
            for r in first + second
        }

        return [
            merged[e] for e in sorted(merged)
        ]

    return parse_log("dual_seed5.log")


def verify_history(name, rows):
    if not rows:
        raise RuntimeError(f"No records found: {name}")

    meta = json.loads(
        (OUTPUT / name /
         "best_seg.weights.json").read_text()
    )

    epoch = meta["epoch"]
    expected = meta["value"]

    selected = [
        r for r in rows
        if r["epoch"] == epoch
    ]

    if not selected:
        raise RuntimeError(
            f"{name}: checkpoint epoch {epoch} not found."
        )

    actual = selected[0]["val_dice"]

    if abs(actual - expected) > 0.000051:
        raise RuntimeError(
            f"{name}: checkpoint mismatch. "
            f"Expected {expected}, found {actual} "
            f"at epoch {epoch}."
        )

    if not all(1 <= r["epoch"] <= 185 for r in rows):
        raise RuntimeError(
            f"{name}: unexpected epoch numbering."
        )

    print(
        f"{name}: "
        f"{len(rows)} epochs, "
        f"best epoch={epoch}, "
        f"DSC={actual*100:.2f}%, "
        f"IoU={selected[0]['val_fg_iou']*100:.2f}%"
    )

    if len(rows) != 185:
        print(
            f"WARNING: {name} has "
            f"{len(rows)} recorded epochs, not 185."
        )

    return epoch


def accuracy_key(rows):
    candidates = [
        "val_cls_acc",
        "val_cls_accuracy",
        "val_accuracy",
        "val_classification_accuracy",
    ]

    for key in candidates:
        if any(key in r for r in rows):
            return key

    raise RuntimeError(
        f"Classification metric not found. "
        f"Available keys: {list(rows[0])}"
    )


def save_csv(name, rows):
    keys = sorted({
        key for row in rows for key in row
    })

    keys.remove("epoch")
    keys.insert(0, "epoch")

    with open(SAVE / f"{name}.csv", "w") as f:
        writer = csv.DictWriter(
            f, fieldnames=keys
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(
    ax, rows, key, color,
    label=None, percentage=True,
    linestyle="-"
):
    epochs = np.arange(1, 186)

    lookup = {
        r["epoch"]: r.get(key, np.nan)
        for r in rows
    }

    values = np.array([
        lookup.get(e, np.nan)
        for e in epochs
    ])

    if percentage:
        values *= 100

    ax.plot(
        epochs, values,
        color=color,
        linewidth=1.6,
        linestyle=linestyle,
        label=label
    )


def phase_lines(ax, labels=False):
    ax.axvline(
        40.5, color="gray",
        linestyle="--", linewidth=1
    )

    ax.axvline(
        95.5, color="gray",
        linestyle="--", linewidth=1
    )

    if labels:
        for x, label in [
            (20, "Phase 1"),
            (68, "Phase 2"),
            (140, "Phase 3")
        ]:
            ax.text(
                x, 0.98, label,
                transform=ax.get_xaxis_transform(),
                ha="center", va="top",
                fontsize=9, color="gray"
            )


def style_axis(ax, title, ylabel):
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xlim(1, 185)
    ax.grid(alpha=0.18, linewidth=0.6)


def save_figure(fig, name):
    for ext in ["png", "pdf"]:
        path = SAVE / f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Saved:", path)

    plt.close(fig)


# ------------------------------------
# Load and verify training histories
# ------------------------------------

histories = {
    "dual_seed42":
        parse_log("dual_seed42.log"),

    "dual_seed5":
        load_seed5(),

    "dual_seed7":
        parse_log("dual_seed7.log"),

    "dual_seed42_bs4-4-4":
        parse_log(
            "dual_seed42_progressive_bs4.log"
        ),

    "dual_seed42_no_progressive_bs4-4-4":
        parse_log(
            "dual_seed42_no_progressive_bs4.log"
        ),
}

print("\nCHECKPOINT VERIFICATION")
print("=" * 70)

best_epochs = {}

for name, rows in histories.items():
    best_epochs[name] = verify_history(name, rows)
    save_csv(name, rows)


# ------------------------------------
# Figure 2: Training history
# ------------------------------------

rows = histories["dual_seed42"]
acc = accuracy_key(rows)

available = {
    key for r in rows for key in r
}

loss_keys = [
    k for k in [
        "val_loss",
        "val_seg_loss",
        "val_cls_loss",
        "val_seg_output_loss",
        "val_cls_output_loss",
        "val_aux1_loss",
        "val_aux2_loss",
    ]
    if k in available
]

# Use up to three actual recorded losses.
# Never fabricate missing component losses.
loss_keys = loss_keys[:3]

nrows = 2 if loss_keys else 1

fig, axes = plt.subplots(
    nrows, 3,
    figsize=(15, 4.5 * nrows),
    squeeze=False,
    constrained_layout=True
)

metrics = [
    ("val_dice", "Dice Similarity Coefficient",
     COLORS["dice"]),

    ("val_fg_iou", "Foreground IoU",
     COLORS["iou"]),

    (acc, "Classification Accuracy",
     COLORS["accuracy"])
]

for ax, (key, title, color) in zip(
    axes[0], metrics
):
    plot_metric(ax, rows, key, color)
    phase_lines(ax)
    style_axis(ax, title, "Score (%)")

if nrows == 2:
    for ax, key in zip(axes[1], loss_keys):
        plot_metric(
            ax, rows, key,
            COLORS["loss"],
            percentage=False
        )

        phase_lines(ax)

        title = (
            key.removeprefix("val_")
            .replace("_", " ")
            .title()
        )

        style_axis(ax, title, "Loss")

    for ax in axes[1][len(loss_keys):]:
        ax.set_visible(False)

fig.suptitle(
    "BushModel v10 Training History (Seed 42)",
    fontweight="bold"
)

save_figure(
    fig,
    "Chapter5_Section5.3_Figure2_Training_History"
)


# ------------------------------------
# Figure 3: Progressive training
# ------------------------------------

progressive = histories[
    "dual_seed42_bs4-4-4"
]

nonprogressive = histories[
    "dual_seed42_no_progressive_bs4-4-4"
]

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.7),
    constrained_layout=True
)

metrics = [
    ("val_dice", "Dice Similarity Coefficient"),
    ("val_fg_iou", "Foreground IoU"),
    ("accuracy", "Classification Accuracy"),
]

for ax, (key, title) in zip(axes, metrics):

    for rows, label, color, ls in [
        (
            progressive,
            "Progressive",
            "#0072B2", "-"
        ),
        (
            nonprogressive,
            "Non-progressive",
            "#D55E00", "--"
        ),
    ]:

        actual_key = (
            accuracy_key(rows)
            if key == "accuracy" else key
        )

        plot_metric(
            ax, rows, actual_key,
            color, label,
            linestyle=ls
        )

    phase_lines(ax)
    style_axis(ax, title, "Score (%)")
    ax.legend(loc="lower right")

fig.suptitle(
    "Effect of Progressive Training",
    fontweight="bold"
)

save_figure(
    fig,
    "Chapter5_Section5.3_Figure3_Progressive_Training"
)


# ------------------------------------
# Figure 4: Three-seed reproducibility
# ------------------------------------

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.7),
    constrained_layout=True
)

for ax, (key, title) in zip(axes, metrics):

    for seed in ["42", "5", "7"]:
        rows = histories[f"dual_seed{seed}"]

        actual_key = (
            accuracy_key(rows)
            if key == "accuracy" else key
        )

        plot_metric(
            ax, rows, actual_key,
            COLORS[seed],
            label=f"Seed {seed}"
        )

    phase_lines(ax)
    style_axis(ax, title, "Score (%)")
    ax.legend(loc="lower right")

fig.suptitle(
    "Multi-Seed Training Reproducibility",
    fontweight="bold"
)

save_figure(
    fig,
    "Chapter5_Section5.4_Figure4_Reproducibility"
)

print("\nALL CHAPTER 5 TRAINING FIGURES GENERATED")
print("Output directory:", SAVE)


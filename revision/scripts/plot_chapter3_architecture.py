from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch
)

# ==========================================
# Output directory
# ==========================================

SAVE = Path(
    "revision/manuscript_figures/Chapter3"
)

SAVE.mkdir(parents=True, exist_ok=True)

# ==========================================
# Figure configuration
# ==========================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none"
})

fig, ax = plt.subplots(figsize=(12, 12.5))

fig.subplots_adjust(
    left=0,
    right=1,
    top=1,
    bottom=0
)

ax.set_xlim(0, 12)
ax.set_ylim(0, 12.5)
ax.axis("off")

fig.patch.set_facecolor("white")

# ==========================================
# Color palette
# ==========================================

BLUE = "#E2ECF9"
BLUE_EDGE = "#375D89"
BLUE_TEXT = "#183958"

GREEN = "#E0F1E9"
GREEN_EDGE = "#4A8972"
GREEN_TEXT = "#174D3C"

PURPLE = "#EAE5F5"
PURPLE_EDGE = "#78649B"

GOLD = "#F8F0DA"
GOLD_EDGE = "#B28B47"
GOLD_TEXT = "#805A22"

GRAY = "#F3F3F1"
GRAY_EDGE = "#929292"

TEXT = "#252525"
SUBTEXT = "#53606B"
ARROW = "#707070"

# ==========================================
# Drawing utilities
# ==========================================

def panel(
    x, y, w, h,
    fc, ec,
    radius=0.13,
    linewidth=1.3,
    dashed=False
):

    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=(
            f"round,pad=0.025,"
            f"rounding_size={radius}"
        ),
        facecolor=fc,
        edgecolor=ec,
        linewidth=linewidth,
        linestyle="--" if dashed else "-",
        zorder=2
    )

    ax.add_patch(patch)


def block(
    x, y, w, h,
    title, details,
    fc=GRAY,
    ec=GRAY_EDGE,
    tc=TEXT,
    title_size=14,
    detail_size=11
):

    panel(x, y, w, h, fc, ec)

    if details:

        ax.text(
            x + w/2,
            y + h*0.76,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=tc,
            zorder=4
        )

        ax.text(
            x + w/2,
            y + h*0.32,
            details,
            ha="center",
            va="center",
            fontsize=detail_size,
            linespacing=1.4,
            color=SUBTEXT,
            zorder=4
        )

    else:

        ax.text(
            x + w/2,
            y + h/2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=tc,
            zorder=4
        )


def arrow(
    x1, y1, x2, y2,
    dashed=False
):

    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="->",
            mutation_scale=15,
            color=ARROW,
            linewidth=1.5,
            linestyle="--" if dashed else "-",
            shrinkA=0,
            shrinkB=0,
            zorder=1
        )
    )


def line(
    x1, y1, x2, y2,
    dashed=False
):

    ax.plot(
        [x1, x2],
        [y1, y2],
        color=ARROW,
        linewidth=1.5,
        linestyle="--" if dashed else "-",
        zorder=1
    )


# ==========================================
# 1. Input MRI
# ==========================================

block(
    3.60, 11.45,
    4.80, 0.75,
    "Input MRI",
    "512 × 512 · grayscale · CLAHE-enhanced",
    title_size=15,
    detail_size=11
)

# ==========================================
# 2. Channel replication
# ==========================================

block(
    3.20, 10.45,
    5.60, 0.72,
    "Channel replication ×3",
    "Pseudo-RGB · ImageNet-pretrained weights",
    title_size=14,
    detail_size=10.5
)

arrow(6.00, 11.45, 6.00, 11.17)

# ==========================================
# 3. Independent encoder branches
# ==========================================

LX = 0.45
RX = 7.00
BW = 4.55

LC = LX + BW/2
RC = RX + BW/2

# Split the common input

line(6.00, 10.45, 6.00, 10.20)

line(LC, 10.20, RC, 10.20)

arrow(LC, 10.20, LC, 9.95)
arrow(RC, 10.20, RC, 9.95)

# Independence annotation

panel(
    5.16, 9.52,
    1.68, 0.53,
    "#FFFFFF",
    GRAY_EDGE,
    dashed=True,
    linewidth=1
)

ax.text(
    6.00, 9.785,
    "No shared parameters\nbetween encoders",
    ha="center",
    va="center",
    fontsize=9,
    color=SUBTEXT
)

# ==========================================
# 4. Dedicated encoders
# ==========================================

block(
    LX, 9.05,
    BW, 0.90,
    "enc_seg — EfficientNetB4",
    "Segmentation-specialized encoder\n"
    "Task-specific segmentation gradients",
    BLUE, BLUE_EDGE, BLUE_TEXT
)

block(
    RX, 9.05,
    BW, 0.90,
    "enc_cls — EfficientNetB4",
    "Classification-specialized encoder\n"
    "Task-specific classification gradients",
    GREEN, GREEN_EDGE, GREEN_TEXT
)

# ==========================================
# 5. Multi-scale feature extraction
# ==========================================

block(
    LX, 8.10,
    BW, 0.70,
    "Stages s1–s4 + bottleneck",
    "Multi-scale spatial features · H/2 to H/32",
    BLUE, BLUE_EDGE, BLUE_TEXT,
    title_size=13,
    detail_size=10
)

block(
    RX, 8.10,
    BW, 0.70,
    "Stages s2–s3 + bottleneck",
    "Multi-scale semantic feature maps",
    GREEN, GREEN_EDGE, GREEN_TEXT,
    title_size=13,
    detail_size=10
)

arrow(LC, 9.05, LC, 8.80)
arrow(RC, 9.05, RC, 8.80)

# ==========================================
# 6. ASPP and multi-scale pooling
# ==========================================

block(
    LX, 7.05,
    BW, 0.80,
    "ASPP module",
    "Dilation rates 2, 4, 6 + GAP branch\n"
    "512-channel projection · dropout 0.3",
    BLUE, BLUE_EDGE, BLUE_TEXT,
    detail_size=10.5
)

block(
    RX, 7.05,
    BW, 0.80,
    "Multi-scale pooling",
    "Global Average Pooling (GAP)\n"
    "Global Max Pooling (GMP)",
    GREEN, GREEN_EDGE, GREEN_TEXT,
    detail_size=10.5
)

arrow(LC, 8.10, LC, 7.85)
arrow(RC, 8.10, RC, 7.85)

# ==========================================
# 7. Decoder and feature fusion
# ==========================================

block(
    LX, 5.75,
    BW, 1.05,
    "Decoder d1–d4",
    "Attention gates · residual blocks\n"
    "CBAM (d1, d2) · deep supervision\n"
    "Multi-scale skip connections",
    BLUE, BLUE_EDGE, BLUE_TEXT,
    detail_size=10.5
)

block(
    RX, 5.75,
    BW, 1.05,
    "Multi-scale Feature Fusion",
    "Concatenation of pooled features\n"
    "FC: 512 → 256 → 128\n"
    "Batch Normalization · ReLU · Dropout",
    PURPLE, PURPLE_EDGE,
    "#50416F",
    title_size=13,
    detail_size=10.5
)

arrow(LC, 7.05, LC, 6.80)
arrow(RC, 7.05, RC, 6.80)

# ==========================================
# 8. Task-specific prediction heads
# ==========================================

block(
    LX, 4.80,
    BW, 0.70,
    "Segmentation prediction",
    "Main mask + two auxiliary outputs",
    BLUE, BLUE_EDGE, BLUE_TEXT,
    title_size=13
)

block(
    RX, 4.80,
    BW, 0.70,
    "4-class softmax",
    "Tumor-type probability vector",
    GREEN, GREEN_EDGE, GREEN_TEXT,
    title_size=13
)

arrow(LC, 5.75, LC, 5.50)
arrow(RC, 5.75, RC, 5.50)

# ==========================================
# 9. Final outputs and task objectives
# ==========================================

block(
    LX, 3.55,
    BW, 1.00,
    "Segmentation mask",
    "512 × 512 binary output\n"
    "Dice · Boundary · Lovász loss",
    "#D4E3F7",
    BLUE_EDGE,
    BLUE_TEXT,
    title_size=14
)

block(
    RX, 3.55,
    BW, 1.00,
    "Tumor type",
    "Glioma · Meningioma · Pituitary · No Tumor\n"
    "Label-smoothed cross-entropy",
    "#D5ECE0",
    GREEN_EDGE,
    GREEN_TEXT,
    title_size=14,
    detail_size=10
)

arrow(LC, 4.80, LC, 4.55)
arrow(RC, 4.80, RC, 4.55)

# Independent optimization annotation

panel(
    5.16, 3.80,
    1.68, 0.55,
    "#FFFFFF",
    GRAY_EDGE,
    dashed=True,
    linewidth=1
)

ax.text(
    6.00, 4.075,
    "Task-specific\nloss functions",
    ha="center",
    va="center",
    fontsize=10,
    color=SUBTEXT
)

# ==========================================
# 10. Progressive training strategy
# ==========================================

TX = 0.45
TY = 0.95
TW = 11.10
TH = 2.12

panel(
    TX, TY, TW, TH,
    "#FFFFFF",
    GRAY_EDGE,
    radius=0.20
)

ax.text(
    TX + 0.24,
    TY + TH - 0.28,
    "Three-phase progressive training strategy",
    ha="left",
    va="center",
    fontsize=14,
    fontweight="bold",
    color=TEXT
)

# Training schedule applies to both branches.
# Dashed lines denote training control,
# not cross-task feature or gradient flow.

line(LC, 3.55, LC, 3.25, dashed=True)
line(RC, 3.55, RC, 3.25, dashed=True)

line(LC, 3.25, RC, 3.25, dashed=True)

arrow(6.00, 3.07, 6.00, 3.25, dashed=True)

# ------------------------------------------
# Phase 1
# ------------------------------------------

block(
    0.70, 1.20,
    3.35, 1.38,
    "Phase 1 · epochs 1–40",
    "enc_seg frozen\n"
    "enc_cls trainable\n"
    "Decoder and classification head trained",
    GOLD, GOLD_EDGE, GOLD_TEXT,
    title_size=12,
    detail_size=9.5
)

# ------------------------------------------
# Phase 2
# ------------------------------------------

block(
    4.325, 1.20,
    3.35, 1.38,
    "Phase 2 · epochs 41–95",
    "Top 50% of enc_seg unfrozen\n"
    "enc_cls remains trainable\n"
    "Partial encoder fine-tuning",
    BLUE, BLUE_EDGE, BLUE_TEXT,
    title_size=12,
    detail_size=9.5
)

# ------------------------------------------
# Phase 3
# ------------------------------------------

block(
    7.95, 1.20,
    3.35, 1.38,
    "Phase 3 · epochs 96–185",
    "enc_seg fully unfrozen\n"
    "enc_cls remains trainable\n"
    "Cosine learning-rate annealing",
    GREEN, GREEN_EDGE, GREEN_TEXT,
    title_size=12,
    detail_size=9.5
)

# ==========================================
# 11. Bottom information panels
# ==========================================

block(
    0.45, 0.15,
    3.45, 0.55,
    "Independent encoders",
    "",
    GRAY, GRAY_EDGE,
    title_size=11.5
)

block(
    4.275, 0.15,
    3.45, 0.55,
    "Task-specific checkpoints",
    "",
    GRAY, GRAY_EDGE,
    title_size=11.5
)

block(
    8.10, 0.15,
    3.45, 0.55,
    "68.21M · 73.36 GFLOPs",
    "",
    GRAY, GRAY_EDGE,
    title_size=11.5
)

# ==========================================
# Export
# ==========================================

filename = (
    "Chapter3_Section3.1_Figure1_Architecture"
)

for ext in ["png", "pdf", "svg"]:

    output = SAVE / f"{filename}.{ext}"

    fig.savefig(
        output,
        dpi=600,
        facecolor="white",
        pad_inches=0
    )

    print("Saved:", output)

plt.close(fig)

print("\nARCHITECTURE FIGURE GENERATED")
print("Resolution: 600 DPI")
print("PNG dimensions: 7200 × 7500 pixels")


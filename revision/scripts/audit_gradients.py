import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import ast
import json
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd

from pathlib import Path

BASE = Path("/data/yahyaisaac/mml")
OUT = BASE / "revision/audit"

# Load only the architecture and loss definitions.
# Do not execute the original training script.

source = BASE / "ablation_p3_unfrozen.py"
tree = ast.parse(source.read_text())

selected = []

for node in tree.body:

    if isinstance(node, (ast.Import, ast.ImportFrom)):
        selected.append(node)

    elif isinstance(node, ast.FunctionDef):
        if node.lineno < 324:
            selected.append(node)

    elif isinstance(node, ast.ClassDef):
        if node.lineno < 324:
            selected.append(node)

    elif isinstance(node, ast.Assign):
        names = [
            t.id for t in node.targets
            if isinstance(t, ast.Name)
        ]

        if "_CCE" in names:
            selected.append(node)

module = ast.Module(
    body=selected,
    type_ignores=[]
)

namespace = {
    "P": {
        "enc_w": str(
            BASE / "efficientnetb4_notop.h5"
        )
    },
    "C": {
        "seg_w": 6.0,
        "cls_w": 4.0
    }
}

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(
        gpu, True
    )

exec(
    compile(module, str(source), "exec"),
    namespace
)

print("Building original architecture...", flush=True)

model = namespace["build_inner"](
    sz=512, nc=4, dr=0.20
)

model.trainable = True
model.enc_seg.trainable = True
model.enc_cls.trainable = True

variables = model.trainable_variables

seg_ids = {
    id(v) for v in model.enc_seg.trainable_variables
}

cls_ids = {
    id(v) for v in model.enc_cls.trainable_variables
}

print("Segmentation encoder variables:", len(seg_ids))
print("Classification encoder variables:", len(cls_ids))

# Use real training images, not test cases.

df = pd.read_csv(
    BASE / "revision/splits/brisc_train.csv"
)

results = []

def load_sample(row):

    path = Path(row["path"])

    img = cv2.imread(str(path), 0)
    img = cv2.resize(img, (512, 512))

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    img = clahe.apply(img)
    img = img.astype(np.float32) / 255.0

    label = int(row["label"])

    mask = np.zeros(
        (512, 512), dtype=np.float32
    )

    if label != 3:

        mask_dir = path.parent.parent / "masks"

        candidates = [
            mask_dir / (path.stem + ext)
            for ext in [".png", ".jpg", ".tif"]
        ]

        mp = next(
            p for p in candidates if p.exists()
        )

        m = cv2.imread(str(mp), 0)

        m = cv2.resize(
            m, (512, 512),
            interpolation=cv2.INTER_NEAREST
        )

        mask = (m > 127).astype(np.float32)

    x = tf.convert_to_tensor(
        img[None, ..., None]
    )

    y_seg = tf.convert_to_tensor(
        mask[None, ..., None]
    )

    y_cls = tf.one_hot([label], 4)

    return x, y_seg, y_cls

def gradient_norm(grads):

    valid = [
        g for g in grads if g is not None
    ]

    if not valid:
        return 0.0

    return float(
        tf.linalg.global_norm(valid).numpy()
    )

def audit_sample(row):

    x, y_seg, y_cls = load_sample(row)

    with tf.GradientTape(persistent=True) as tape:

        seg, aux1, aux2, cls = model(
            x, training=False
        )

        loss_seg = 6.0 * (
            namespace["seg_loss"](y_seg, seg)
            + 0.3 * namespace["_dice_loss"](
                y_seg, aux1
            )
            + 0.3 * namespace["_dice_loss"](
                y_seg, aux2
            )
        )

        loss_cls = 4.0 * namespace["cls_loss"](
            y_cls, cls
        )

    gs = tape.gradient(loss_seg, variables)
    gc = tape.gradient(loss_cls, variables)

    del tape

    seg_to_seg = [
        g for v, g in zip(variables, gs)
        if id(v) in seg_ids
    ]

    cls_to_seg = [
        g for v, g in zip(variables, gc)
        if id(v) in seg_ids
    ]

    seg_to_cls = [
        g for v, g in zip(variables, gs)
        if id(v) in cls_ids
    ]

    cls_to_cls = [
        g for v, g in zip(variables, gc)
        if id(v) in cls_ids
    ]

    shared = [
        v.name
        for v, a, b in zip(variables, gs, gc)
        if a is not None and b is not None
    ]

    return {
        "image": row["path"],
        "label": int(row["label"]),
        "seg_loss_to_seg_norm":
            gradient_norm(seg_to_seg),
        "cls_loss_to_seg_norm":
            gradient_norm(cls_to_seg),
        "seg_loss_to_cls_norm":
            gradient_norm(seg_to_cls),
        "cls_loss_to_cls_norm":
            gradient_norm(cls_to_cls),
        "cls_to_seg_connected_variables":
            sum(g is not None for g in cls_to_seg),
        "seg_to_cls_connected_variables":
            sum(g is not None for g in seg_to_cls),
        "shared_gradient_variables": len(shared)
    }

# Three samples per class.
for label in range(4):

    samples = df[df.label == label].sample(
        n=3, random_state=42
    )

    for _, row in samples.iterrows():

        result = audit_sample(row)
        results.append(result)

        print(
            json.dumps(result, indent=2),
            flush=True
        )

res = pd.DataFrame(results)

res.to_csv(
    OUT / "gradient_audit.csv",
    index=False
)

summary = {
    "samples": len(res),
    "shared_encoder_variables":
        len(seg_ids & cls_ids),
    "maximum_cls_to_seg_gradient":
        float(res.cls_loss_to_seg_norm.max()),
    "maximum_seg_to_cls_gradient":
        float(res.seg_loss_to_cls_norm.max()),
    "maximum_shared_gradient_variables":
        int(res.shared_gradient_variables.max()),
    "mean_seg_to_seg_gradient":
        float(res.seg_loss_to_seg_norm.mean()),
    "mean_cls_to_cls_gradient":
        float(res.cls_loss_to_cls_norm.mean())
}

with open(
    OUT / "gradient_summary.json", "w"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== GRADIENT AUDIT SUMMARY ===")
print(json.dumps(summary, indent=2))

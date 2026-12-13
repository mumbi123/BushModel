import hashlib
import json
import csv
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from sklearn.model_selection import train_test_split

BASE = Path("/data/yahyaisaac/mml")
OUT = BASE / "revision/audit"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
issues = []

def get_files(directory):
    return sorted(
        f for f in directory.glob("*")
        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

def add_image(path, dataset, split, label, mask=None):
    img = cv2.imread(str(path), 0)

    if img is None:
        issues.append([str(path), "Unreadable image"])
        return

    raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    resized = cv2.resize(img, (512, 512))
    pixel_hash = hashlib.sha256(
        resized.tobytes()
    ).hexdigest()

    small = cv2.resize(img, (32, 32))
    dct = cv2.dct(np.float32(small))
    low = dct[:8, :8].flatten()
    bits = low > np.median(low[1:])

    phash = int(
        "".join("1" if b else "0" for b in bits), 2
    )

    rows.append({
        "path": str(path),
        "dataset": dataset,
        "split": split,
        "label": label,
        "sha256": raw_hash,
        "pixel_hash": pixel_hash,
        "phash": phash
    })

    if mask is not None:
        if not mask.exists() or cv2.imread(str(mask), 0) is None:
            issues.append([str(path), "Missing or invalid mask"])

print("Scanning BRISC2025...", flush=True)

class_map = {"gl": 0, "me": 1, "pi": 2}

for split in ["train", "test"]:
    root = BASE / "segmentation_task" / split

    for f in get_files(root / "images"):
        label = next(
            (class_map[x] for x in f.stem.split("_")
             if x in class_map), None
        )

        if label is None:
            continue

        mask = next(
            (root / "masks" / (f.stem + ext)
             for ext in [".png", ".jpg", ".tif"]
             if (root / "masks" / (f.stem + ext)).exists()),
            root / "masks" / (f.stem + ".png")
        )

        add_image(f, "BRISC", split, label, mask)

    directory = BASE / "classification_task" / split / "no_tumor"

    for f in get_files(directory):
        add_image(f, "BRISC", split, 3)

print("Scanning Kaggle...", flush=True)

root = BASE / "Brain Tumor Segmentation Dataset"
folder_map = {"0": 3, "1": 0, "2": 1, "3": 2}

for folder, label in folder_map.items():
    for f in get_files(root / "image" / folder):
        add_image(f, "Kaggle", "original", label)

summary = {}

# Reconstruct the oversampling leakage mechanism
for dataset in ["BRISC", "Kaggle"]:

    data = [
        r for r in rows
        if r["dataset"] == dataset
        and r["split"] in ["train", "original"]
    ]

    if not data:
        raise RuntimeError(f"No images found: {dataset}")

    labels = np.array([r["label"] for r in data])
    ids = np.arange(len(data))

    oversampled = np.concatenate([
        ids,
        np.repeat(ids[labels == 0], 2)
    ])

    if dataset == "BRISC":
        tr, va = train_test_split(
            oversampled,
            test_size=0.15,
            random_state=42,
            stratify=labels[oversampled]
        )
        partitions = {"train": tr, "validation": va}

    else:
        trv, te = train_test_split(
            oversampled,
            test_size=0.20,
            random_state=42,
            stratify=labels[oversampled]
        )

        tr, va = train_test_split(
            trv,
            test_size=0.125,
            random_state=42,
            stratify=labels[trv]
        )

        partitions = {
            "train": tr,
            "validation": va,
            "test": te
        }

    overlap = {}

    for a, b in combinations(partitions, 2):
        shared = set(partitions[a]) & set(partitions[b])
        overlap[f"{a}_vs_{b}"] = len(shared)

    summary[dataset] = {
        "original_images": len(data),
        "oversampled_images": len(oversampled),
        "partition_sizes": {
            k: len(v) for k, v in partitions.items()
        },
        "shared_source_images": overlap
    }

# Include remaining BRISC classification images
for split in ["train", "test"]:
    for folder, label in [
        ("glioma", 0),
        ("meningioma", 1),
        ("pituitary", 2)
    ]:
        directory = BASE / "classification_task" / split / folder

        for f in get_files(directory):
            add_image(f, "BRISC", split, label)

# Exact duplicate detection
print("Checking exact duplicates...", flush=True)

groups = defaultdict(list)

for r in rows:
    groups[r["pixel_hash"]].append(r)

exact = []

for h, group in groups.items():
    for a, b in combinations(group, 2):
        if (a["dataset"], a["split"]) != (
            b["dataset"], b["split"]
        ):
            exact.append([
                a["path"], b["path"],
                a["dataset"], a["split"],
                b["dataset"], b["split"]
            ])

summary["exact_cross_partition_pairs"] = len(exact)

# Near-duplicate screening
print("Checking near-duplicate candidates...", flush=True)

native_groups = defaultdict(dict)

for r in rows:
    key = (r["dataset"], r["split"])
    native_groups[key][r["pixel_hash"]] = r

near = []

for ga, gb in combinations(native_groups, 2):
    print(f"Comparing {ga} against {gb}", flush=True)

    for a in native_groups[ga].values():
        for b in native_groups[gb].values():

            if a["pixel_hash"] == b["pixel_hash"]:
                continue

            distance = (
                a["phash"] ^ b["phash"]
            ).bit_count()

            if distance <= 4:
                near.append([
                    a["path"], b["path"], distance
                ])

summary["near_duplicate_candidates"] = len(near)
summary["input_issues"] = len(issues)
summary["total_scanned_images"] = len(rows)
summary["patient_independence_verified"] = False

def save_csv(name, header, records):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)

save_csv(
    "exact_overlap.csv",
    ["image_a", "image_b", "dataset_a",
     "split_a", "dataset_b", "split_b"],
    exact
)

save_csv(
    "near_duplicates.csv",
    ["image_a", "image_b", "hash_distance"],
    near
)

save_csv(
    "input_issues.csv",
    ["path", "issue"],
    issues
)

with open(OUT / "image_manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

with open(OUT / "audit_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== FINAL AUDIT RESULTS ===")
print(json.dumps(summary, indent=2))
print("\nReports saved to:", OUT)

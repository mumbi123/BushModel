import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

OUT = Path("revision/audit")
DEST = Path("revision/splits")
DEST.mkdir(parents=True, exist_ok=True)

SEED = 42

df = pd.read_csv(
    OUT / "image_manifest.csv"
)

near = pd.read_csv(
    OUT / "verified_near_duplicates.csv"
)

# Union-find for duplicate grouping
parent = {
    h: h for h in df["pixel_hash"].unique()
}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    a, b = find(a), find(b)
    if a != b:
        parent[max(a, b)] = min(a, b)

path_hash = dict(
    zip(df["path"], df["pixel_hash"])
)

# Conservatively group suspicious pairs
suspect = near[
    near["status"].isin([
        "high_similarity",
        "manual_review"
    ])
]

for _, row in suspect.iterrows():
    a = path_hash.get(row["image_a"])
    b = path_hash.get(row["image_b"])

    if a is not None and b is not None:
        union(a, b)

df["group_id"] = df["pixel_hash"].map(find)

# Identify groups containing inconsistent labels
conflicts = df.groupby(
    "group_id"
)["label"].nunique()

conflict_ids = set(
    conflicts[conflicts > 1].index
)

df[df.group_id.isin(conflict_ids)].to_csv(
    DEST / "excluded_label_conflicts.csv",
    index=False
)

df = df[
    ~df.group_id.isin(conflict_ids)
].copy()

# Record all BRISC groups, including excluded ones,
# to screen the external Kaggle pool conservatively
original = pd.read_csv(
    OUT / "image_manifest.csv"
)

brisc_all_groups = {
    find(h) for h in original.loc[
        original.dataset == "BRISC",
        "pixel_hash"
    ]
}

brisc = df[df.dataset == "BRISC"].copy()

# Preserve segmentation images and no-tumor images
# rather than duplicate classification copies
brisc = brisc[
    brisc.path.str.contains(
        "/segmentation_task/"
    ) |
    (
        brisc.path.str.contains(
            "/classification_task/"
        ) &
        (brisc.label == 3)
    )
].copy()

# Preserve official test groups
test_groups = set(
    original.loc[
        (original.dataset == "BRISC") &
        (original.split == "test"),
        "pixel_hash"
    ].map(find)
)

test = brisc[
    brisc.split == "test"
].copy()

train_pool = brisc[
    (brisc.split == "train") &
    (~brisc.group_id.isin(test_groups))
].copy()

removed = brisc[
    (brisc.split == "train") &
    (brisc.group_id.isin(test_groups))
]

removed.to_csv(
    DEST / "excluded_train_test_overlap.csv",
    index=False
)

# Consolidate exact duplicate images
train_pool = train_pool.sort_values(
    "path"
).drop_duplicates("pixel_hash")

test = test.sort_values(
    "path"
).drop_duplicates("pixel_hash")

# Split by duplicate group, not individual image
groups = train_pool[
    ["group_id", "label"]
].drop_duplicates("group_id")

train_ids, val_ids = train_test_split(
    groups["group_id"].values,
    test_size=0.15,
    random_state=SEED,
    stratify=groups["label"].values
)

train = train_pool[
    train_pool.group_id.isin(train_ids)
].copy()

val = train_pool[
    train_pool.group_id.isin(val_ids)
].copy()

# Kaggle external evaluation candidates
kaggle = df[df.dataset == "Kaggle"].copy()

external = kaggle[
    ~kaggle.group_id.isin(brisc_all_groups)
].sort_values("path").drop_duplicates(
    "pixel_hash"
)

# Verify partition independence by detected groups
a = set(train.group_id)
b = set(val.group_id)
c = set(test.group_id)
d = set(external.group_id)

assert not (a & b)
assert not (a & c)
assert not (b & c)
assert not (d & brisc_all_groups)

partitions = {
    "brisc_train": train,
    "brisc_validation": val,
    "brisc_test": test,
    "kaggle_external_candidates": external
}

summary = {}

CLASS_NAMES = {
    0: "Glioma",
    1: "Meningioma",
    2: "Pituitary",
    3: "No Tumor"
}

for name, data in partitions.items():

    data = data.copy()
    data["assigned_split"] = name

    data.to_csv(
        DEST / f"{name}.csv",
        index=False
    )

    summary[name] = {
        "images": len(data),
        "unique_groups": int(
            data.group_id.nunique()
        ),
        "class_distribution": {
            CLASS_NAMES[int(k)]: int(v)
            for k, v in
            data.label.value_counts().items()
        }
    }

summary["excluded_label_conflict_groups"] = len(
    conflict_ids
)

summary["excluded_brisc_train_overlap_rows"] = len(
    removed
)

summary["suspect_pairs_grouped"] = len(suspect)

summary["detected_group_overlap"] = 0
summary["patient_independence_verified"] = False
summary["oversampling_applied"] = False
summary["seed"] = SEED

with open(
    DEST / "clean_split_summary.json", "w"
) as f:
    json.dump(summary, f, indent=2)

print("\n=== CORRECTED PARTITIONS ===")
print(json.dumps(summary, indent=2))
print("\nManifests saved to:", DEST)

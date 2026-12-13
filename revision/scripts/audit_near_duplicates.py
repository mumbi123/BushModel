import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.metrics import structural_similarity

OUT = Path("revision/audit")

df = pd.read_csv(OUT / "near_duplicates.csv")

results = []

print("Verifying near-duplicate candidates...", flush=True)

for i, row in df.iterrows():

    a = cv2.imread(row["image_a"], 0)
    b = cv2.imread(row["image_b"], 0)

    if a is None or b is None:
        continue

    a = cv2.resize(a, (512, 512))
    b = cv2.resize(b, (512, 512))

    x = a.astype(np.float32) / 255.0
    y = b.astype(np.float32) / 255.0

    ssim = structural_similarity(
        x, y, data_range=1.0
    )

    if x.std() > 0 and y.std() > 0:
        corr = np.corrcoef(
            x.flatten(), y.flatten()
        )[0, 1]
    else:
        corr = float("nan")

    mae = np.mean(np.abs(x - y))

    if ssim >= 0.98 and corr >= 0.99:
        status = "high_similarity"
    elif ssim >= 0.90 and corr >= 0.95:
        status = "manual_review"
    else:
        status = "not_high_similarity"

    results.append({
        "image_a": row["image_a"],
        "image_b": row["image_b"],
        "hash_distance": row["hash_distance"],
        "ssim": float(ssim),
        "correlation": float(corr),
        "mae": float(mae),
        "status": status
    })

    if (i + 1) % 50 == 0:
        print(f"Processed {i+1}/{len(df)}", flush=True)

res = pd.DataFrame(results)

res.to_csv(
    OUT / "verified_near_duplicates.csv",
    index=False
)

print("\n=== NEAR-DUPLICATE SUMMARY ===")
print(res["status"].value_counts().to_string())

print("\n=== TOP 20 MOST SIMILAR PAIRS ===")

print(
    res.sort_values("ssim", ascending=False)[
        ["hash_distance", "ssim",
         "correlation", "mae", "status"]
    ].head(20).to_string(index=False)
)

print("\nSaved verified_near_duplicates.csv")

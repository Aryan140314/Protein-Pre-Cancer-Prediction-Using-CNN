"""
Sort preprocessed protein images into cancer and non_cancer subfolders
for PyTorch ImageFolder training (Train_1.py / Train_2.py).

Note on class order:
    ImageFolder assigns class indices alphabetically:
      - 'cancer'     -> 0
      - 'non_cancer' -> 1
    This matches app/app.py (cancer_prob = 1.0 - sigmoid(output)).
"""

import csv
import json
import os
import shutil

PROJECT_ROOT = r"D:\Protein-Pre-Cancer-Prediction-Using-CNN-main"
IMG_DIR = os.path.join(PROJECT_ROOT, "dataset_images")
META_JSON_PATH = os.path.join(PROJECT_ROOT, "data", "metadata.json")
CANCER_ID_CSV = os.path.join(PROJECT_ROOT, "data", "final_mapping.csv")

CANCER_DIR = os.path.join(IMG_DIR, "cancer")
NON_CANCER_DIR = os.path.join(IMG_DIR, "non_cancer")


def load_cancer_ids(csv_path: str) -> set[str]:
    cancer_ids = set()
    if not os.path.exists(csv_path):
        return cancer_ids
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        field = "ID" if "ID" in reader.fieldnames else reader.fieldnames[1]
        for row in reader:
            if row.get(field):
                cancer_ids.add(row[field].strip())
    return cancer_ids


def main() -> None:
    os.makedirs(CANCER_DIR, exist_ok=True)
    os.makedirs(NON_CANCER_DIR, exist_ok=True)

    metadata = {}
    if os.path.exists(META_JSON_PATH):
        with open(META_JSON_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        print(f"Loaded {len(metadata)} entries from metadata.json")

    cancer_ids = load_cancer_ids(CANCER_ID_CSV)
    print(f"Loaded {len(cancer_ids)} cancer IDs from final_mapping.csv")

    moved_cancer = 0 
    moved_non_cancer = 0

    for fname in os.listdir(IMG_DIR):
        src_path = os.path.join(IMG_DIR, fname)
        if not os.path.isfile(src_path) or not fname.lower().endswith(".png"):
            continue

        if fname in metadata:
            is_cancer = metadata[fname].get("label", 0) == 1
        else:
            is_cancer = any(cid in fname for cid in cancer_ids)

        dst_dir = CANCER_DIR if is_cancer else NON_CANCER_DIR
        dst_path = os.path.join(dst_dir, fname)
        shutil.move(src_path, dst_path)

        if is_cancer:
            moved_cancer += 1
        else:
            moved_non_cancer += 1

    print("\nDONE!")
    print(f"Cancer images     : {moved_cancer} -> {CANCER_DIR}")
    print(f"Non-cancer images : {moved_non_cancer} -> {NON_CANCER_DIR}")


if __name__ == "__main__":
    main()

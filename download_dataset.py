"""
Dataset Downloader for Protein Pre-Cancer Prediction
Downloads AlphaFold PDB structures for all UniProt IDs in final_mapping.csv

Usage:
    python download_dataset.py

Requirements:
    pip install requests tqdm
"""

import os
import csv
import time
import requests
from tqdm import tqdm
from pathlib import Path

# ============================================================
# CONFIG — paths are already set correctly for this project
# ============================================================

PROJECT_ROOT   = r"D:\Protein-Pre-Cancer-Prediction-Using-CNN-main"
CANCER_CSV     = os.path.join(PROJECT_ROOT, "data", "final_mapping.csv")
OUTPUT_DIR     = os.path.join(PROJECT_ROOT, "For Testing", "cancer 3d", "dataset_raw")
FAILED_LOG     = os.path.join(PROJECT_ROOT, "data", "download_failed.txt")

# AlphaFold download URL template
# v4 = latest model version (also try v3 if v4 not found)
ALPHAFOLD_URL  = "https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v4.pdb"
ALPHAFOLD_URL_V3 = "https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v3.pdb"

DELAY_SECONDS  = 0.3   # polite delay between requests (don't hammer the server)

# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_uniprot_ids(csv_path):
    """Load all UniProt IDs from final_mapping.csv"""
    ids = []
    try:
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            # Column is 'ID' (UniProt accession)
            field = "ID" if "ID" in reader.fieldnames else reader.fieldnames[1]
            for row in reader:
                uid = row[field].strip()
                if uid:
                    ids.append(uid)
        print(f"✅ Loaded {len(ids)} UniProt IDs from CSV")
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
    return ids


def download_pdb(uniprot_id, output_dir, session):
    """Download a single PDB file from AlphaFold. Returns True on success."""
    out_path = os.path.join(output_dir, f"{uniprot_id}.pdb")

    # Skip if already downloaded
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        return True

    # Try v4 first, then v3
    for url_template in [ALPHAFOLD_URL, ALPHAFOLD_URL_V3]:
        url = url_template.format(uniprot_id=uniprot_id)
        try:
            response = session.get(url, timeout=30)
            if response.status_code == 200:
                with open(out_path, "wb") as f:
                    f.write(response.content)
                return True
        except requests.RequestException:
            continue

    return False  # Both versions failed


def main():
    uniprot_ids = load_uniprot_ids(CANCER_CSV)
    if not uniprot_ids:
        print("❌ No IDs found. Check your CSV file.")
        return

    # Remove duplicates while preserving order
    seen = set()
    unique_ids = []
    for uid in uniprot_ids:
        if uid not in seen:
            seen.add(uid)
            unique_ids.append(uid)

    print(f"📋 Unique IDs to download: {len(unique_ids)}")
    print(f"📂 Saving to: {OUTPUT_DIR}\n")

    failed = []
    success = 0

    with requests.Session() as session:
        session.headers.update({"User-Agent": "ProteinCancerPrediction/1.0"})

        for uid in tqdm(unique_ids, desc="⬇️  Downloading PDB files"):
            ok = download_pdb(uid, OUTPUT_DIR, session)
            if ok:
                success += 1
            else:
                failed.append(uid)
            time.sleep(DELAY_SECONDS)

    # Save failed IDs
    if failed:
        with open(FAILED_LOG, "w") as f:
            f.write("\n".join(failed))
        print(f"\n⚠️  {len(failed)} IDs not found on AlphaFold (saved to data/download_failed.txt)")
        print("   These may be very short or uncharacterized proteins — safe to skip.")

    print(f"\n✨ DONE!")
    print(f"✅ Downloaded : {success} / {len(unique_ids)}")
    print(f"📂 Folder     : {OUTPUT_DIR}")
    print(f"\n👉 Next step  : python preprocessing/Advance_pre-processing.py")


if __name__ == "__main__":
    main()

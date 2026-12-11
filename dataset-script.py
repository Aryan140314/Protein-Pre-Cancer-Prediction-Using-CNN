import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

URL = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/UP000005640_9606_HUMAN_v6.tar"
OUTPUT_FILE = "UP000005640_9606_HUMAN_v6.tar"
NUM_PARTS = 16  # 16 parallel connections

# 1. Get exact file size
head = requests.head(URL, allow_redirects=True, timeout=30)
total_size = int(head.headers["Content-Length"])
part_size = total_size // NUM_PARTS
print(f"Total file size: {total_size / (1024**3):.2f} GB | Downloading in {NUM_PARTS} parallel parts...")

# 2. Pre-allocate file on disk if not present
if not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) != total_size:
    with open(OUTPUT_FILE, "wb") as f:
        f.truncate(total_size)

progress_bar = tqdm(total=total_size, unit="B", unit_scale=True, unit_divisor=1024)

def download_chunk(part_idx):
    start = part_idx * part_size
    end = total_size - 1 if part_idx == NUM_PARTS - 1 else (start + part_size - 1)
    headers = {"Range": f"bytes={start}-{end}"}

    while True:
        try:
            with requests.get(URL, headers=headers, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(OUTPUT_FILE, "r+b") as f:
                    f.seek(start)
                    for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
                        if chunk:
                            f.write(chunk)
                            start += len(chunk)
                            progress_bar.update(len(chunk))
            break
        except Exception:
            # Automatically resumes this specific slice from its last written byte
            headers = {"Range": f"bytes={start}-{end}"}

with ThreadPoolExecutor(max_workers=NUM_PARTS) as executor:
    futures = [executor.submit(download_chunk, i) for i in range(NUM_PARTS)]
    for future in as_completed(futures):
        future.result()

progress_bar.close()
print("Download complete!")
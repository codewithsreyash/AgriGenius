"""Parallel downloader for the PlantVillage color dataset from Hugging Face.
Uses plain HTTPS GETs against the resolve endpoint (robust under concurrency)
with retries and exponential backoff."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

import requests

REPO = "leoho36/plant_village_dataset"
LOCAL_DIR = os.path.join("data", "plantvillage")
MANIFEST = os.path.join("data", "pv_filelist.json")
MAX_WORKERS = 16
MAX_RETRIES = 4

SESSION = requests.Session()


def download_one(rel_path):
    dest = os.path.join(LOCAL_DIR, *rel_path.split("/"))
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return rel_path, None
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = (f"https://huggingface.co/datasets/{REPO}/resolve/main/"
           + quote(rel_path))
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 0:
                with open(dest, "wb") as f:
                    f.write(r.content)
                return rel_path, None
            last_err = f"HTTP {r.status_code}"
            if r.status_code == 429:
                time.sleep(2 ** attempt + attempt)
                continue
        except Exception as e:
            last_err = str(e)
        time.sleep(1.5 * (attempt + 1))
    return rel_path, last_err


def main():
    with open(MANIFEST, "r", encoding="utf-8") as f:
        files = json.load(f)

    done = 0
    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(download_one, fp): fp for fp in files}
        for fut in as_completed(futures):
            rel, err = fut.result()
            done += 1
            if err:
                failed.append((rel, err))
            if done % 2000 == 0:
                rate = done / (time.time() - t0)
                print(f"[{done}/{len(files)}] {rate:.0f}/s, {len(failed)} failed",
                      flush=True)

    # Second pass over failures
    if failed:
        print(f"Retry pass for {len(failed)} failures...", flush=True)
        still = []
        for rel, _ in failed:
            _, err = download_one(rel)
            if err:
                still.append((rel, err))
        failed = still

    print(f"COMPLETE: {len(files) - len(failed)}/{len(files)} downloaded "
          f"in {time.time()-t0:.0f}s", flush=True)
    if failed:
        with open("data/pv_download_failures.json", "w") as f:
            json.dump(failed, f, indent=1)
        print(f"{len(failed)} failures -> data/pv_download_failures.json",
              flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

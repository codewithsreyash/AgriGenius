"""Materializes the PlantVillage color dataset from HF parquet shards into
data/plantvillage/color/<Class_Name>/<file>.jpg — identical layout to the
original Kaggle dataset, so all downstream scripts work unchanged.

Skips files that already exist with the same byte size (resumable)."""
import os
import json
import glob
import pyarrow.parquet as pq

from modules.preprocessing import CLASS_NAMES_38

PARQUET_GLOBS = [
    "data/pv_parquet_test/data/*.parquet",
    "data/pv_parquet_train/data/*.parquet",
]
OUT_DIR = os.path.join("data", "plantvillage", "color")


def label_names_from_schema(path):
    t = pq.read_table(path)
    md = json.loads(t.schema.metadata[b"huggingface"])
    return md["info"]["features"]["label"]["names"], t


def main():
    files = []
    for g in PARQUET_GLOBS:
        files.extend(glob.glob(g))
    if not files:
        raise FileNotFoundError("No parquet shards found; download them first.")

    written = skipped = 0
    seen = set()
    for pf in sorted(files):
        names, table = label_names_from_schema(pf)
        assert len(names) == 38
        images = table.column("image").to_pylist()
        labels = table.column("label").to_pylist()
        print(f"{os.path.basename(pf)}: {len(images)} rows", flush=True)
        for img, lab in zip(images, labels):
            folder = CLASS_NAMES_38[int(lab)]
            fname = os.path.basename(img["path"])
            key = (folder, fname)
            if key in seen:
                continue
            seen.add(key)
            dest = os.path.join(OUT_DIR, folder, fname)
            if os.path.exists(dest) and os.path.getsize(dest) == len(img["bytes"]):
                skipped += 1
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f:
                f.write(img["bytes"])
            written += 1
            if written % 5000 == 0:
                print(f"  wrote {written} (skipped {skipped})", flush=True)

    print(f"DONE: wrote={written} skipped={skipped} total_unique={len(seen)}")


if __name__ == "__main__":
    main()

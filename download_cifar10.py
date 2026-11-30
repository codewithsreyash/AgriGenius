"""Resumable CIFAR-10 tarball downloader (Toronto mirror is slow; resume on drop)."""
import os
import requests

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DEST = os.path.join("data", "cifar10", "cifar-10-python.tar.gz")

os.makedirs(os.path.dirname(DEST), exist_ok=True)

pos = os.path.getsize(DEST) if os.path.exists(DEST) else 0
headers = {"Range": f"bytes={pos}-"} if pos else {}
with requests.get(URL, headers=headers, stream=True, timeout=60) as r:
    r.raise_for_status()
    mode = "ab" if pos else "wb"
    with open(DEST, mode) as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
print("done", os.path.getsize(DEST))

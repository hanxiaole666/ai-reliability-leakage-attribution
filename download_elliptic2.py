#!/usr/bin/env python3
"""Fetch the lightweight Elliptic2 files and locate the pooled subgraph features.

The 88+ GB background graph is not needed. The three labeled-subgraph CSVs are
downloaded from the Hugging Face mirror; the 130-d pooled embeddings and labels
are copied from a local Elliptic2 cache if available.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "elliptic2"
MIRROR = "https://hf-mirror.com/datasets/mendozzzz/elliptic2-data-set/resolve/main/"
DEFAULT_CACHE = Path("D:/Financial Micro-Modelling Project/ccfa-financial-blockchain/data/elliptic2")

EXPECTED = {
    "nodes.csv": "c39fe3ac90da31b0684ec2c55d52225aa41a8fa1edccff8aff5ae1fd8817de18",
    "edges.csv": "cd5706110242ddb5505074f65287c45f1ff7dbfb52a0ef1c2e6a45da569e3ad0",
    "connected_components.csv": "79511c49f76110d0feae7feda7e85279bc442efe31f5e7a9f53b2caf0019062b",
    "elliptic2_subgraph_embeddings.npy": "b9dd5187d019ccd97acce9f64571d58d1924f1a59d024ba9a42368d2d2c268ed",
    "elliptic2_subgraph_labels.npy": "8fa1ccc37ad8564997c55b00660660554853900e9cf4cf9d11d466fa4ae26b1c",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str):
    target = OUT / name
    if target.exists() and sha256(target) == EXPECTED[name]:
        print(f"[skip] {name}")
        return
    url = MIRROR + name
    print(f"[download] {name} <- {url}")
    with urlopen(url, timeout=180) as r, target.open("wb") as fh:
        shutil.copyfileobj(r, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-source", default=str(DEFAULT_CACHE))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("nodes.csv", "edges.csv", "connected_components.csv"):
        download(name)
    cache = Path(args.cache_source)
    for name in ("elliptic2_subgraph_embeddings.npy", "elliptic2_subgraph_labels.npy"):
        target = OUT / name
        if target.exists() and sha256(target) == EXPECTED[name]:
            print(f"[skip] {name}")
            continue
        src = cache / name
        if not src.exists():
            raise FileNotFoundError(
                f"{name} not found. Place the pooled features in {OUT} or pass --cache-source.")
        shutil.copy2(src, target)
        print(f"[copy] {name} <- {src}")
    for name, digest in EXPECTED.items():
        got = sha256(OUT / name)
        assert got == digest, f"SHA256 mismatch for {name}: {got}"
    print("Elliptic2 lightweight data ready.")


if __name__ == "__main__":
    main()

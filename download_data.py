#!/usr/bin/env python3
"""Download the public Elliptic dataset only when it is missing.

Commands
--------
    python download_data.py --out data                 # auto: skip if present, else Kaggle API
    python download_data.py --out data --force         # re-download and refresh manifest
    python download_data.py --out data --source manual # print manual instructions only

Credentials (either form):
    1) env KAGGLE_USERNAME / KAGGLE_KEY
    2) ~/.kaggle/kaggle.json  {"username": "...", "key": "..."}

No Kaggle Python package is required: the public dataset-download REST endpoint
is called anonymously first; credentials are used only if the anonymous request
fails. A public Hugging Face mirror is the final fallback.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

REQUIRED = [
    "elliptic_txs_features.csv",
    "elliptic_txs_classes.csv",
    "elliptic_txs_edgelist.csv",
]
DATASET_SLUG = "ellipticco/elliptic-data-set"
DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_SLUG}"


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def all_present(out: Path) -> bool:
    return all((out / name).is_file() and (out / name).stat().st_size > 0 for name in REQUIRED)


def write_manifest(out: Path, reason: str) -> None:
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "reason": reason,
        "source": DATASET_SLUG,
        "files": {
            name: {
                "size_bytes": (out / name).stat().st_size,
                "sha256": sha256(out / name),
            }
            for name in REQUIRED
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (out / "download.log").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, ensure_ascii=False) + "\n")


def credentials() -> tuple[str, str] | None:
    user = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if user and key:
        return user, key
    path = Path.home() / ".kaggle" / "kaggle.json"
    if path.exists():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if obj.get("username") and obj.get("key"):
                return str(obj["username"]), str(obj["key"])
        except (json.JSONDecodeError, OSError):
            pass
    return None


def _install_from_zip(payload: bytes, out: Path, reason: str) -> bool:
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(out)
    for path in list(out.rglob("elliptic_txs_*.csv")):
        target = out / path.name
        if path.resolve() != target.resolve():
            target.write_bytes(path.read_bytes())
        if path.parent != out:
            path.unlink()
    if all_present(out):
        write_manifest(out, reason)
        log("DOWNLOAD_OK")
        return True
    log(f"DOWNLOAD_INCOMPLETE: missing {[n for n in REQUIRED if not (out / n).exists()]}")
    return False


def fetch_kaggle(out: Path, timeout: int = 1800) -> bool:
    """Anonymous first: the public Kaggle dataset needs no credentials via REST."""
    attempts = [("anonymous", Request(DOWNLOAD_URL))]
    creds = credentials()
    if creds:
        user, key = creds
        token = base64.b64encode(f"{user}:{key}".encode()).decode()
        attempts.append(("authenticated", Request(
            DOWNLOAD_URL, headers={"Authorization": f"Basic {token}"})))
    for label, req in attempts:
        log(f"Attempting Kaggle REST download ({label}) ...")
        for attempt in range(1, 3):
            try:
                with urlopen(req, timeout=timeout) as resp:
                    payload = resp.read()
                log(f"Downloaded {len(payload)} bytes; extracting")
                return _install_from_zip(payload, out, f"auto-download-kaggle-{label}")
            except Exception as exc:
                log(f"KAGGLE_{label}_ATTEMPT_{attempt}_FAILED {type(exc).__name__}: {exc}")
                if attempt == 1:
                    time.sleep(2)
    return False


HF_MIRROR_BASE = "https://hf-mirror.com/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main"


def fetch_hf_mirror(out: Path, timeout: int = 3600) -> bool:
    """Fallback: three individual CSVs from a public Hugging Face mirror."""
    log("Attempting Hugging Face mirror fallback ...")
    tmp_files = []
    try:
        for name in REQUIRED:
            dest = out / (name + ".part")
            with urlopen(Request(f"{HF_MIRROR_BASE}/{name}"), timeout=timeout) as resp, dest.open("wb") as fh:
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    fh.write(block)
            tmp_files.append(dest)
            log(f"Mirror file {name}: {dest.stat().st_size} bytes")
        for src, name in zip(tmp_files, REQUIRED):
            src.replace(out / name)
        write_manifest(out, "auto-download-hf-mirror")
        log("DOWNLOAD_OK")
        return True
    except Exception as exc:
        log(f"HF_MIRROR_FAILED {type(exc).__name__}: {exc}")
        for path in tmp_files:
            try:
                path.unlink()
            except OSError:
                pass
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data", help="directory holding the three Elliptic CSVs")
    ap.add_argument("--source", choices=["auto", "kaggle", "manual"], default="auto")
    ap.add_argument("--force", action="store_true", help="download even when files exist")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if all_present(out) and not args.force:
        log("DATA_PRESENT: skip download")
        write_manifest(out, "skipped-existing-files")
        return 0

    if args.source == "manual":
        log("Manual download: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set")
        log("Place elliptic_txs_features.csv / classes.csv / edgelist.csv into " + str(out))
        return 3

    if fetch_kaggle(out):
        return 0
    if fetch_hf_mirror(out):
        return 0

    log("FALLBACK=TOY: pipeline can still run with --data-mode toy")
    return 3


if __name__ == "__main__":
    sys.exit(main())

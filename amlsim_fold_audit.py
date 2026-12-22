#!/usr/bin/env python3
"""Audit AMLSim split sizes for P1, P2 and P2b.

P2b matches the test illicit prior by randomising nodes within chronological
blocks, but it still holds out late time blocks. This script records the actual
train/test sizes to distinguish small-fold artefacts from temporal drift.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src import amlsim as AM
from src.engine import Config, resolve_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs_elliptic" / "analysis_amlsim_fold_sizes.csv"

os.environ.setdefault("AMLSIM_LIMIT", "5000")


def main() -> None:
    bundle = AM.load_amlsim(str(ROOT / "data" / "AMLSim"))
    y = bundle.y.numpy()
    rows = []
    for proto in ("P1", "P2", "P2b"):
        sizes = []
        for seed in range(10):
            cfg = Config(exp_id="audit", model="xgb", protocol=proto,
                         seed=seed, data_mode="amlsim")
            tr, _, te = resolve_split(bundle, cfg)
            sizes.append((len(tr), int(y[tr].sum()), len(te), int(y[te].sum())))
        a = np.asarray(sizes, dtype=float)
        rows.append({"protocol": proto,
                     "train_nodes": a[:, 0].mean(),
                     "train_positives": a[:, 1].mean(),
                     "test_nodes": a[:, 2].mean(),
                     "test_positives": a[:, 3].mean(),
                     "test_prior": a[:, 3].mean() / a[:, 2].mean()})
    frame = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

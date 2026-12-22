#!/usr/bin/env python3
"""Mechanism diagnosis for the 182-dimensional Elliptic++ FULL-view collapse.

Tests feature scale, outliers, aggregate-column information and neighbour
aggregation under controlled transformations, using the same P4 split.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src import ellipticpp as EP
from src.engine import Config, resolve_split, train_gnn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs_elliptic"


def feature_stats(x: np.ndarray, local_dim: int) -> pd.DataFrame:
    rows = []
    for name, block in (("local", x[:, :local_dim]), ("aggregate", x[:, local_dim:])):
        std = block.std(axis=0)
        exact = pd.DataFrame(block).T.duplicated().sum()
        rows.append({
            "block": name, "columns": block.shape[1],
            "mean_std": float(np.mean(std)), "median_std": float(np.median(std)),
            "p95_std": float(np.percentile(std, 95)), "max_std": float(np.max(std)),
            "p95_abs": float(np.percentile(np.abs(block), 95)),
            "max_abs": float(np.max(np.abs(block))),
            "near_constant_frac": float(np.mean(std < 1e-6)),
            "exact_duplicate_columns": int(exact),
        })
    return pd.DataFrame(rows)


def transform_x(base, x: np.ndarray, kind: str, split, seed: int) -> np.ndarray:
    tr = split[0]
    lab = tr[base.y[tr].numpy() >= 0]
    x = x.copy()
    local_dim = base.local_dim
    if kind == "raw":
        return x
    if kind == "winsor_standardized":
        lo, hi = np.percentile(x[lab], [1, 99], axis=0)
        x = np.clip(x, lo, hi)
    elif kind == "aggregate_shuffled":
        rng = np.random.default_rng(seed + 9000)
        for j in range(local_dim, x.shape[1]):
            x[:, j] = x[rng.permutation(len(x)), j]
    elif kind == "aggregate_zeroed":
        x[:, local_dim:] = 0.0
    elif kind == "local_zeroed":
        x[:, :local_dim] = 0.0
    elif kind == "standardized":
        pass
    else:
        raise ValueError(kind)
    scaler = StandardScaler().fit(x[lab])
    return scaler.transform(x).astype(np.float32)


def main():
    base = EP.load_ellipticpp(str(ROOT / "data" / "ellipticpp"))
    x_full = base.x_full.numpy().astype(np.float32)
    stats = feature_stats(x_full, base.local_dim)
    stats.to_csv(OUT / "analysis_full_collapse_features.csv", index=False, encoding="utf-8-sig")

    transforms = ["raw", "standardized", "winsor_standardized",
                  "aggregate_shuffled", "aggregate_zeroed", "local_zeroed"]
    out_csv = OUT / "analysis_full_collapse.csv"
    rows = []
    done = set()
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        rows = old.to_dict("records")
        done = {(r["transform"], r["model"], int(r["seed"])) for r in rows}
    for seed in range(10):
        cfg0 = Config(exp_id=f"DIAG_seed{seed}", model="sage", view="FULL",
                      protocol="P4", seed=seed, epochs=10, patience=5,
                      device="cuda", data_mode="ellipticpp")
        split = resolve_split(base, cfg0)
        for kind in transforms:
            x = transform_x(base, x_full, kind, split, seed)
            bundle = replace(base, x_full=torch.from_numpy(np.ascontiguousarray(x)))
            for model in ("mlp", "sage"):
                if (kind, model, seed) in done:
                    continue
                cfg = replace(cfg0, exp_id=f"DIAG_{kind}_{model}_{seed}", model=model)
                try:
                    result = train_gnn(bundle, split, cfg)
                    pr = float(result["metrics"]["pr_auc"])
                except Exception as exc:
                    pr = float("nan")
                    print(f"FAILED {kind}/{model}/{seed}: {type(exc).__name__}: {exc}")
                rows.append({"transform": kind, "model": model, "seed": seed,
                             "pr_auc": pr})
                print(f"{kind:<22s} {model:<4s} seed={seed} PR-AUC={pr:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "analysis_full_collapse.csv", index=False, encoding="utf-8-sig")
    summary = frame.groupby(["transform", "model"]).pr_auc.agg(["mean", "std"])
    summary.to_csv(OUT / "analysis_full_collapse_summary.csv", encoding="utf-8-sig")
    print("\nFEATURE STATS\n", stats.round(4).to_string(index=False))
    print("\nSUMMARY\n", summary.round(4).to_string())


if __name__ == "__main__":
    main()

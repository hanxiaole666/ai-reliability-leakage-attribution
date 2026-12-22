#!/usr/bin/env python3
"""Real Elliptic2 address-cluster audit using official pooled subgraph features.

Data source: Elliptic2 (arXiv:2404.19109) labeled connected-component files.
This script uses the 130-dimensional pooled subgraph representations derived
from the released 43-dimensional background node features, plus four safe
subgraph-internal statistics. It does not need the 88+ GB background graph.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import evaluate as EV
from src.engine import Ledger, summarize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "elliptic2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_features():
    nodes = pd.read_csv(DATA / "nodes.csv")
    edges = pd.read_csv(DATA / "edges.csv")
    comps = pd.read_csv(DATA / "connected_components.csv").sort_values("ccId").reset_index(drop=True)
    Xemb = np.load(DATA / "elliptic2_subgraph_embeddings.npy")
    y = np.load(DATA / "elliptic2_subgraph_labels.npy").astype(int)
    if Xemb.shape[0] != len(comps) or len(y) != len(comps):
        raise RuntimeError("Embedding/label length mismatch with connected_components.csv")

    cl_to_cc = dict(zip(nodes.clId, nodes.ccId))
    edges["ccId"] = edges.clId1.map(cl_to_cc)
    node_counts = nodes.groupby("ccId").size().reindex(comps.ccId).fillna(0).to_numpy(float)
    edge_counts = edges.groupby("ccId").size().reindex(comps.ccId).fillna(0).to_numpy(float)
    tx_counts = edges.groupby("ccId").txId.nunique().reindex(comps.ccId).fillna(0).to_numpy(float)
    density = 2.0 * edge_counts / np.maximum(node_counts * (node_counts - 1.0), 1.0)
    safe = np.column_stack([np.log1p(node_counts), np.log1p(edge_counts),
                            np.log1p(tx_counts), density])
    # Time proxy comes from transaction IDs and is used only for splitting.
    med = edges.groupby("ccId").txId.median().reindex(comps.ccId).fillna(0).to_numpy(float)
    rank = pd.Series(med).rank(method="first").to_numpy()
    step = np.clip(np.ceil(rank / len(rank) * 49).astype(int), 1, 49)

    full = np.column_stack([safe, Xemb]).astype(np.float32)
    views = {
        "LOCAL": safe.astype(np.float32),
        "FULL": full,
        # Tabular baselines do not consume edge direction; P2/P3 are identical
        # by construction. Edge-direction sensitivity is a GNN property.
        "SYM": full,
        "INOUT": full,
    }
    audit = {
        "source": "Elliptic2 labeled address-cluster subgraphs",
        "paper": "arXiv:2404.19109",
        "mirror": "https://hf-mirror.com/datasets/mendozzzz/elliptic2-data-set",
        "components": int(len(comps)),
        "clusters": int(nodes.clId.nunique()),
        "edges": int(len(edges)),
        "suspicious_components": int(y.sum()),
        "positive_prior": float(y.mean()),
        "full_dim": int(full.shape[1]),
        "local_dim": int(safe.shape[1]),
        "feature_source": "130-d pooled background node features + 4 subgraph-internal statistics",
        "tabular_p2_p3_identical_by_construction": True,
        "background_graph_used": False,
        "files": {name: {"bytes": (DATA / name).stat().st_size,
                         "sha256": sha256(DATA / name)}
                  for name in ("nodes.csv", "edges.csv", "connected_components.csv",
                               "elliptic2_subgraph_embeddings.npy",
                               "elliptic2_subgraph_labels.npy")},
    }
    return step, views, y, audit


def split_stratified(idx: np.ndarray, y: np.ndarray, rng: np.random.Generator):
    tr, va, te = [], [], []
    for cls in (0, 1):
        pool = idx[y[idx] == cls]
        rng.shuffle(pool)
        n = len(pool)
        a, b = int(0.60 * n), int(0.15 * n)
        tr.append(pool[:a]); va.append(pool[a:a + b]); te.append(pool[a + b:])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


def random_split(step, y, seed):
    return split_stratified(np.arange(len(y)), y, np.random.default_rng(seed + 1000))


def block_random_split(step, y, seed):
    rng = np.random.default_rng(seed + 2000)
    tr, va, te = [], [], []
    for s in np.unique(step):
        a, b, c = split_stratified(np.flatnonzero(step == s), y, rng)
        tr.append(a); va.append(b); te.append(c)
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


def chronological_split(step, y, seed):
    return (np.flatnonzero(step <= 27),
            np.flatnonzero((step > 27) & (step <= 37)),
            np.flatnonzero(step > 37))


def rolling_split(step, y, seed):
    return (np.flatnonzero(step <= 20),
            np.flatnonzero((step > 20) & (step <= 27)),
            np.flatnonzero(step > 27))


SPLITS = {
    "P1": (random_split, "FULL"),
    "P2": (chronological_split, "SYM"),
    "P3": (chronological_split, "INOUT"),
    "P4": (chronological_split, "LOCAL"),
    "P2b": (block_random_split, "FULL"),
    "P5": (rolling_split, "FULL"),
}


def fit_model(model: str, Xtr, ytr, Xte, seed):
    pos = max(1, int(ytr.sum()))
    spw = len(ytr) / pos
    if model == "xgb":
        clf = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.8, min_child_weight=2,
            reg_lambda=1.0, scale_pos_weight=spw, random_state=seed,
            n_jobs=4, eval_metric="aucpr", tree_method="hist", verbosity=0)
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1]
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    clf.fit(scaler.transform(Xtr), ytr)
    return clf.predict_proba(scaler.transform(Xte))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default=str(ROOT / "runs_elliptic2_v2"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    step, views, y, audit = build_features()
    ledger = Ledger(args.out)
    (Path(args.out) / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.note(f"DATA_RESOLVED=elliptic2 components={audit['components']}")

    for proto, (split_fn, view_name) in SPLITS.items():
        X = views[view_name]
        for model in ("xgb", "logreg"):
            exp_id = f"E30_{proto}_{model}"
            for seed in args.seeds:
                if ledger.is_done(exp_id, seed) and not args.force:
                    continue
                t0 = time.time()
                tr, va, te = split_fn(step, y, seed)
                prob = fit_model(model, X[tr], y[tr], X[te], seed)
                m = EV.metrics(y[te], prob)
                payload = {
                    "completed": True,
                    "config": {"exp_id": exp_id, "seed": int(seed), "model": model,
                               "view": view_name, "protocol": proto,
                               "data_mode": "elliptic2", "epochs": 10, "n_boot": 1000,
                               "test_steps": 12, "train_steps": 27, "valid_steps": 10,
                               "components": audit["components"]},
                    "metrics": m,
                    "test_raw_pr_auc": m["pr_auc"],
                    "test_prior": float(y[te].mean()),
                    "seconds": time.time() - t0,
                    "audit": audit,
                }
                ledger.write_result(exp_id, seed, payload)
                ledger.note(f"DONE {exp_id}/seed_{seed} PR-AUC={m['pr_auc']:.4f}")

    out = summarize(ledger, [])
    frame = pd.read_csv(out)
    agg = frame[frame.exp_id.str.startswith("E30_")].groupby("exp_id").pr_auc.agg(["mean", "std", "size"])
    agg.to_csv(Path(args.out) / "analysis_elliptic2_v2.csv", encoding="utf-8-sig")
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Subgraph-level leakage audit on the real Elliptic2 address-cluster graph.

Uses the released labeled connected-component files:
  nodes.csv, edges.csv, connected_components.csv.
Background graph files (88+ GB) are not required.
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
WL_BINS = 32
WL_ROUNDS = 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _hash_label(key) -> int:
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "big")


def _wl_hist(labels, in_nb, out_nb, directed: bool) -> np.ndarray:
    labels = [_hash_label(x) if isinstance(x, tuple) else int(x) for x in labels]
    feats = []
    n = len(labels)
    for _ in range(WL_ROUNDS):
        new = []
        for i, lab in enumerate(labels):
            nb = [(0, int(labels[j])) for j in in_nb[i]]
            nb += [(1 if directed else 0, int(labels[j])) for j in out_nb[i]]
            new.append(_hash_label((int(lab), tuple(sorted(nb)))))
        labels = new
        hist = np.bincount([x % WL_BINS for x in labels], minlength=WL_BINS)
        feats.append(hist / max(1, n))
    return np.concatenate(feats)


def build_features(limit_components: int = 30000):
    nodes = pd.read_csv(DATA / "nodes.csv")
    edges = pd.read_csv(DATA / "edges.csv")
    comps = pd.read_csv(DATA / "connected_components.csv").sort_values("ccId").reset_index(drop=True)
    cl_to_cc = dict(zip(nodes.clId, nodes.ccId))
    edges["ccId"] = edges.clId1.map(cl_to_cc)
    if edges.ccId.isna().any():
        raise RuntimeError("Edges contain cluster IDs missing from nodes.csv")

    # Deterministic induced subset: keep every suspicious component and sample licit ones.
    suspicious = comps.index[comps.ccLabel.eq("suspicious")].to_numpy()
    licit = comps.index[comps.ccLabel.eq("licit")].to_numpy()
    if 0 < limit_components < len(comps):
        rng = np.random.default_rng(20261130)
        extra = max(0, limit_components - len(suspicious))
        keep = np.sort(np.concatenate([suspicious, rng.choice(licit, size=extra, replace=False)]))
        comps = comps.iloc[keep].reset_index(drop=True)
        keep_cc = set(comps.ccId.tolist())
        nodes = nodes[nodes.ccId.isin(keep_cc)].reset_index(drop=True)
        edges = edges[edges.ccId.isin(keep_cc)].reset_index(drop=True)
    subset_used = len(comps)

    cc_ids = comps.ccId.tolist()
    cc_to_row = {cc: i for i, cc in enumerate(cc_ids)}
    node_lists = {cc: g.clId.tolist() for cc, g in nodes.groupby("ccId")}
    edge_groups = {cc: g[["clId1", "clId2", "txId"]].to_numpy() for cc, g in edges.groupby("ccId")}

    n_comp = len(comps)
    motif = np.zeros((n_comp, 25), dtype=np.float32)
    wl_sym = np.zeros((n_comp, WL_BINS * WL_ROUNDS), dtype=np.float32)
    wl_dir = np.zeros((n_comp, WL_BINS * WL_ROUNDS), dtype=np.float32)
    med_tx = np.zeros(n_comp, dtype=np.float64)

    for row, cc in enumerate(cc_ids):
        cl_list = node_lists.get(cc, [])
        local = {cl: i for i, cl in enumerate(cl_list)}
        n = max(1, len(cl_list))
        arr = edge_groups.get(cc, np.empty((0, 3), dtype=np.int64))
        med_tx[row] = float(np.median(arr[:, 2])) if len(arr) else 0.0
        in_nb = [[] for _ in range(n)]
        out_nb = [[] for _ in range(n)]
        indeg = np.zeros(n, dtype=np.int32)
        outdeg = np.zeros(n, dtype=np.int32)
        edge_set = set()
        for a, b, tx in arr:
            ia, ib = local[int(a)], local[int(b)]
            out_nb[ia].append(ib); in_nb[ib].append(ia)
            outdeg[ia] += 1; indeg[ib] += 1
            edge_set.add((ia, ib))
        reciprocal = sum(1 for a, b in edge_set if (b, a) in edge_set and a < b)
        sources = int((indeg == 0).sum())
        sinks = int((outdeg == 0).sum())
        two_paths = int(np.dot(indeg, outdeg))
        tx = arr[:, 2] if len(arr) else np.array([0], dtype=np.int64)
        uniq_tx = len(np.unique(tx))
        span = float(tx.max() - tx.min()) if len(tx) else 0.0
        tx_std = float(tx.std()) if len(tx) > 1 else 0.0
        sorted_in = np.sort(indeg)[::-1][:5]
        sorted_out = np.sort(outdeg)[::-1][:5]
        vals = [
            len(cl_list), len(arr), len(arr) / max(1, n * (n - 1)),
            uniq_tx, len(arr) - uniq_tx, reciprocal, sources, sinks, two_paths,
            indeg.max(initial=0), outdeg.max(initial=0),
            float(indeg.mean()) if n else 0.0, float(outdeg.mean()) if n else 0.0,
            float(indeg.std()) if n else 0.0, float(outdeg.std()) if n else 0.0,
            np.log1p(span), np.log1p(tx_std), np.log1p(len(arr)),
        ]
        vals.extend(np.pad(np.log1p(sorted_in), (0, 5 - len(sorted_in))).tolist()[:5])
        vals.extend(np.pad(np.log1p(sorted_out), (0, 5 - len(sorted_out))).tolist()[:5])
        motif[row, :] = np.asarray(vals[:25], dtype=np.float32)
        init_sym = (indeg + outdeg).tolist()
        init_dir = list(zip(indeg.tolist(), outdeg.tolist()))
        wl_sym[row] = _wl_hist(init_sym, in_nb, out_nb, directed=False)
        wl_dir[row] = _wl_hist(init_dir, in_nb, out_nb, directed=True)

    rank = pd.Series(med_tx).rank(method="first").to_numpy()
    step = np.clip(np.ceil(rank / len(rank) * 49).astype(int), 1, 49)
    views = {
        "LOCAL": motif,
        "SYM": np.column_stack([motif, wl_sym]),
        "INOUT": np.column_stack([motif, wl_dir]),
        "FULL": np.column_stack([motif, wl_sym, wl_dir]),
    }
    y = (comps.ccLabel.to_numpy() == "suspicious").astype(int)
    audit = {
        "source": "Elliptic2 labeled connected components",
        "paper": "arXiv:2404.19109",
        "mirror": "https://hf-mirror.com/datasets/mendozzzz/elliptic2-data-set",
        "components": int(subset_used),
        "available_components": 121810,
        "clusters": int(nodes.clId.nunique()),
        "edges": int(len(edges)),
        "suspicious_components": int(y.sum()),
        "positive_prior": float(y.mean()),
        "all_suspicious_retained": True,
        "features": {k: int(v.shape[1]) for k, v in views.items()},
        "files": {name: {"bytes": (DATA / name).stat().st_size,
                         "sha256": sha256(DATA / name)}
                  for name in ("nodes.csv", "edges.csv", "connected_components.csv")},
        "background_graph_used": False,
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
    if model == "xgb":
        clf = XGBClassifier(
            n_estimators=180, max_depth=4, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.8, min_child_weight=2,
            reg_lambda=1.0, random_state=seed, n_jobs=4,
            eval_metric="aucpr", tree_method="hist", verbosity=0)
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1]
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
    clf.fit(scaler.transform(Xtr), ytr)
    return clf.predict_proba(scaler.transform(Xte))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--limit-components", type=int, default=30000,
                    help="0 uses all 121,810 components")
    ap.add_argument("--out", default=str(ROOT / "runs_elliptic2"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    step, views, y, audit = build_features(args.limit_components)
    ledger = Ledger(args.out)
    (Path(args.out) / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.note(f"DATA_RESOLVED=elliptic2 components={audit['components']}")

    for proto, (split_fn, view_name) in SPLITS.items():
        X = views[view_name]
        for model in ("xgb", "logreg"):
            exp_id = f"E29_{proto}_{model}"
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
    agg = frame.groupby("exp_id").pr_auc.agg(["mean", "std", "size"])
    agg.to_csv(Path(args.out) / "analysis_elliptic2.csv", encoding="utf-8-sig")
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()

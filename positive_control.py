#!/usr/bin/env python3
"""Synthetic positive controls for the audit probes.

Builds a controlled transaction graph with known ground truth, then injects
future edges, forward-looking aggregate features, and visible neighbour labels.
The feature probe uses the same Ridge-R^2 statistic as lfeat_audit.py.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from src import data as D
from src.engine import graph_stats_features


def make_control(seed=0, n=3000, num_steps=12, leak_fraction=0.0):
    rng = np.random.default_rng(seed)
    time = np.sort(rng.integers(1, num_steps + 1, size=n)).astype(np.int64)
    x_local = rng.standard_normal((n, D.LOCAL_DIM)).astype(np.float32)
    src, dst = [], []
    parents = [[] for _ in range(n)]
    children = [[] for _ in range(n)]
    for v in range(1, n):
        cand = np.flatnonzero(time[:v] < time[v])
        if len(cand):
            k = int(min(len(cand), rng.integers(1, 4)))
            for p in rng.choice(cand, size=k, replace=False):
                p = int(p)
                src.append(p); dst.append(v)
                parents[v].append(p); children[p].append(v)

    # Labels are assortative on past parents, so neighbour labels are predictive.
    signal = x_local[:, 0] - 0.7 * x_local[:, 1]
    y = np.zeros(n, dtype=np.int64)
    for v in range(n):
        parent_mean = float(np.mean([y[p] for p in parents[v]])) if parents[v] else 0.0
        logit = 1.8 * signal[v] + 2.2 * (parent_mean - 0.5)
        y[v] = int(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
    unknown = rng.random(n) < 0.20
    y[unknown] = -1

    x_agg = rng.normal(0.0, 0.1, size=(n, D.AGG_DIM)).astype(np.float32)
    k = int(round(D.AGG_DIM * leak_fraction))
    for v in range(n):
        if children[v] and k:
            x_agg[v, :k] = x_local[children[v], :k].mean(axis=0)
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0).astype(np.int64))
    bundle = D.Bundle(
        x_full=torch.from_numpy(np.concatenate([x_local, x_agg], axis=1)),
        x_local=torch.from_numpy(x_local),
        x_agg=torch.from_numpy(x_agg),
        y=torch.from_numpy(y),
        time=torch.from_numpy(time),
        edge_index=edge_index,
        edge_index_sym=torch.cat([edge_index, edge_index.flip(0)], dim=1),
        source="positive_control",
    )
    bundle.audit = D.audit(bundle, extra={"synthetic_control": True,
                                          "leak_fraction": leak_fraction})
    return bundle


def neighbour_mean(edge_index, x, n):
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    acc = np.zeros((n, x.shape[1]), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    np.add.at(acc, dst, x[src])
    np.add.at(cnt, dst, 1.0)
    mask = cnt > 0
    acc[mask] /= cnt[mask, None]
    return acc


def lfeat_r2(bundle):
    n = bundle.num_nodes
    x = bundle.x_local.numpy()
    outgoing = neighbour_mean(bundle.edge_index.flip(0), x, n)
    agg = bundle.x_agg.numpy()
    tr, te = train_test_split(np.arange(n), test_size=0.25, random_state=0)
    r2s = []
    for j in range(agg.shape[1]):
        m = Ridge(alpha=1.0)
        m.fit(outgoing[tr], agg[tr, j])
        r2s.append(m.score(outgoing[te], agg[te, j]))
    return float(np.mean(r2s))


def label_probe(bundle, mode="test_leak"):
    tr, va, te = D.toy_split(bundle.time)
    # The synthetic graph uses 12 steps; force a valid 55/20/25 split.
    steps = np.sort(np.unique(bundle.time.numpy()))
    tr = np.flatnonzero(np.isin(bundle.time.numpy(), steps[:7]))
    va = np.flatnonzero(np.isin(bundle.time.numpy(), steps[7:9]))
    te = np.flatnonzero(np.isin(bundle.time.numpy(), steps[9:]))
    x = bundle.x_local.numpy()
    y = bundle.y.numpy()
    ltr = tr[y[tr] >= 0]
    lte = te[y[te] >= 0]
    out = []
    vis = "train_only" if mode == "train_only" else "test_leak"
    xf = graph_stats_features(bundle, x, tr, y, vis)
    if mode == "direct_leak":
        direct = np.where(y >= 0, np.clip(y, 0, 1), 0.5).astype(np.float32)
        xf = np.concatenate([xf, direct[:, None]], axis=1)
    clf = ExtraTreesClassifier(n_estimators=150, max_depth=8, random_state=0,
                               class_weight="balanced", n_jobs=2)
    clf.fit(xf[ltr], y[ltr])
    p = clf.predict_proba(xf[lte])[:, 1]
    return float(average_precision_score(y[lte], p))


def main():
    rows = []
    clean_r2, label_clean, label_leak, label_direct = [], [], [], []
    for seed in range(10):
        clean = make_control(seed=seed, leak_fraction=0.0)
        clean_r2.append(lfeat_r2(clean))
        label_clean.append(label_probe(clean, "train_only"))
        label_leak.append(label_probe(clean, "test_leak"))
        label_direct.append(label_probe(clean, "direct_leak"))
        for alpha in (0.01, 0.05, 0.10, 0.20, 1.00):
            inj = make_control(seed=seed, leak_fraction=alpha)
            rows.append({"probe": "forward_aggregate_features", "seed": seed,
                         "intensity": alpha, "statistic": lfeat_r2(inj)})

    clean_r2 = np.asarray(clean_r2)
    label_clean = np.asarray(label_clean)
    label_leak = np.asarray(label_leak)
    label_direct = np.asarray(label_direct)
    label_delta = label_leak - label_clean
    direct_delta = label_direct - label_clean
    threshold = float(np.percentile(clean_r2, 95))

    out = []
    out.append({"probe": "forward_aggregate_features", "condition": "clean",
                "mean": float(clean_r2.mean()), "sd": float(clean_r2.std(ddof=1)),
                "threshold_95": threshold, "detected": False, "intensity": 0.0})
    for alpha in (0.01, 0.05, 0.10, 0.20, 1.00):
        vals = np.asarray([r["statistic"] for r in rows if abs(r["intensity"] - alpha) < 1e-9])
        out.append({"probe": "forward_aggregate_features", "condition": f"inject_{alpha:.2f}",
                    "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                    "threshold_95": threshold, "detected": bool(vals.mean() > threshold),
                    "intensity": alpha})

    rng = np.random.default_rng(0)
    boot = [float(np.mean(rng.choice(label_delta, size=len(label_delta), replace=True)))
            for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out.append({"probe": "test_time_neighbour_labels", "condition": "clean_train_only",
                "mean": float(label_clean.mean()), "sd": float(label_clean.std(ddof=1)),
                "threshold_95": 0.0, "detected": False, "intensity": 0.0})
    out.append({"probe": "test_time_neighbour_labels", "condition": "inject_test_labels",
                "mean": float(label_leak.mean()), "sd": float(label_leak.std(ddof=1)),
                "threshold_95": 0.0, "detected": bool(lo > 0), "intensity": 1.0})
    out.append({"probe": "test_time_neighbour_labels", "condition": "delta",
                "mean": float(label_delta.mean()), "sd": float(label_delta.std(ddof=1)),
                "threshold_95": 0.0, "detected": bool(lo > 0), "intensity": 1.0})
    rng2 = np.random.default_rng(1)
    boot2 = [float(np.mean(rng2.choice(direct_delta, size=len(direct_delta), replace=True)))
             for _ in range(5000)]
    lo2, hi2 = np.percentile(boot2, [2.5, 97.5])
    out.append({"probe": "test_time_neighbour_labels", "condition": "inject_direct_label",
                "mean": float(label_direct.mean()), "sd": float(label_direct.std(ddof=1)),
                "threshold_95": 0.0, "detected": bool(lo2 > 0), "intensity": 2.0})
    out.append({"probe": "test_time_neighbour_labels", "condition": "direct_delta",
                "mean": float(direct_delta.mean()), "sd": float(direct_delta.std(ddof=1)),
                "threshold_95": 0.0, "detected": bool(lo2 > 0), "intensity": 2.0})

    frame = pd.DataFrame(out)
    frame.to_csv("runs_elliptic/analysis_positive_control.csv", index=False, encoding="utf-8-sig")
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

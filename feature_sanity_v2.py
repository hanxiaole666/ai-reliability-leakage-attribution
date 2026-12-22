#!/usr/bin/env python3
"""Per-view regularisation-path sanity check for Elliptic and Elliptic++.

Each view selects its own LogisticRegression C on the validation set; no C is
shared across views. This addresses the fixed-regularisation objection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from src import data as D
from src import ellipticpp as EP

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]


def build_views(bundle):
    x_full = bundle.x_full.numpy()
    local = bundle.x_local.numpy()
    agg = bundle.x_agg.numpy()
    return {
        "LOCAL": local,
        "AGG": agg,
        "FULL": x_full,
        "AGG_ONLY_STD": np.concatenate([local, agg], axis=1),
    }


def fit_view(x, y, tr, va, te, std_agg_only=False, local_dim=93):
    n_tr, n_va, n_te = len(tr), len(va), len(te)
    if std_agg_only:
        scaler = StandardScaler().fit(np.asarray(x[tr][:, local_dim:], dtype=float))
        xtr = np.concatenate([x[tr][:, :local_dim],
                              scaler.transform(x[tr][:, local_dim:])], axis=1)
        xva = np.concatenate([x[va][:, :local_dim],
                              scaler.transform(x[va][:, local_dim:])], axis=1)
        xte = np.concatenate([x[te][:, :local_dim],
                              scaler.transform(x[te][:, local_dim:])], axis=1)
    else:
        scaler = StandardScaler().fit(np.asarray(x[tr], dtype=float))
        xtr, xva, xte = scaler.transform(x[tr]), scaler.transform(x[va]), scaler.transform(x[te])
    path = []
    best = (-1.0, None, None)
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(xtr, y[tr])
        v = average_precision_score(y[va], clf.predict_proba(xva)[:, 1])
        t = average_precision_score(y[te], clf.predict_proba(xte)[:, 1])
        path.append({"C": C, "val_pr_auc": v, "test_pr_auc": t})
        if v > best[0]:
            best = (v, C, t)
    return {"best_C": best[1], "val_pr_auc": best[0], "test_pr_auc": best[2]}, path


def main():
    rows = []
    bundles = [("elliptic", D.load_elliptic("data")),
               ("ellipticpp", EP.load_ellipticpp("data/ellipticpp"))]
    for source, bundle in bundles:
        tr, va, te = D.chronological_split(bundle.time)
        y = bundle.y.numpy()
        ltr = tr[y[tr] >= 0]
        lva = va[y[va] >= 0]
        lte = te[y[te] >= 0]
        for view, x in build_views(bundle).items():
            best, path = fit_view(x, y, ltr, lva, lte,
                                  std_agg_only=(view == "AGG_ONLY_STD"),
                                  local_dim=bundle.local_dim)
            rows.append({"dataset": source, "view": view,
                         "best_C": best["best_C"], "val_pr_auc": best["val_pr_auc"],
                         "test_pr_auc": best["test_pr_auc"],
                         "path": ";".join(f"{p['C']:.0e}:{p['val_pr_auc']:.3f}" for p in path)})
    out = pd.DataFrame(rows)
    out.to_csv("runs_elliptic/analysis_feature_sanity_v2.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

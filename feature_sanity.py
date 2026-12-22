#!/usr/bin/env python3
"""Feature-view sanity checks for M5 of the external review."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from src import data as D


def main():
    b = D.load_elliptic("data")
    tr, va, te = D.chronological_split(b.time)
    labelled_tr = tr[b.y[tr].numpy() >= 0]
    labelled_te = te[b.y[te].numpy() >= 0]
    ytr = b.y[labelled_tr].numpy()
    yte = b.y[labelled_te].numpy()
    x = b.x_full.numpy()

    rows = []
    blocks = {"local": slice(0, D.LOCAL_DIM), "aggregate": slice(D.LOCAL_DIM, D.FULL_DIM)}
    for name, sl in blocks.items():
        block = x[:, sl]
        mi = mutual_info_classif(block[labelled_tr], ytr, random_state=0, n_neighbors=5)
        rows.append({"check": "mutual_information", "block": name,
                     "mean_mi": float(mi.mean()), "sum_mi": float(mi.sum()),
                     "mean_abs": float(np.mean(np.abs(block))), "std_mean": float(np.mean(block.std(axis=0)))})

    rng = np.random.default_rng(7)
    for view, cols in (("local", slice(0, D.LOCAL_DIM)),
                       ("aggregate", slice(D.LOCAL_DIM, D.FULL_DIM)),
                       ("full", slice(0, D.FULL_DIM))):
        xv = x[:, cols]
        scaler = StandardScaler().fit(xv[labelled_tr])
        xv = np.clip(scaler.transform(xv), -10, 10)
        for tag, label_vec in (("real", ytr), ("permuted", rng.permutation(ytr))):
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1)
            clf.fit(xv[labelled_tr], label_vec)
            p = clf.predict_proba(xv[labelled_te])[:, 1]
            rows.append({"check": "label_permutation", "block": view, "label": tag,
                         "test_pr_auc": float(average_precision_score(yte, p))})

    # Standardise only aggregate columns, keep local columns unchanged.
    xa = x[:, D.LOCAL_DIM:].copy()
    sc = StandardScaler().fit(xa[labelled_tr])
    xa = np.clip(sc.transform(xa), -10, 10)
    x_mix = np.concatenate([x[:, :D.LOCAL_DIM], xa], axis=1)
    sc2 = StandardScaler().fit(x_mix[labelled_tr])
    xm = np.clip(sc2.transform(x_mix), -10, 10)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1)
    clf.fit(xm[labelled_tr], ytr)
    p = clf.predict_proba(xm[labelled_te])[:, 1]
    rows.append({"check": "aggregate_only_standardised", "block": "full",
                 "test_pr_auc": float(average_precision_score(yte, p))})

    out = pd.DataFrame(rows)
    path = "runs_elliptic/analysis_feature_sanity.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print("written", path)


if __name__ == "__main__":
    main()

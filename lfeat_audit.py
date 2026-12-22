#!/usr/bin/env python3
"""Lfeat audit: compare released aggregate columns with recomputed neighbour summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from src import data as D


def neighbour_mean(edge_index, x, n):
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    acc = np.zeros((n, x.shape[1]), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    np.add.at(acc, dst, x[src])
    np.add.at(cnt, dst, 1.0)
    mask = cnt > 0
    acc[mask] /= cnt[mask, None]
    return acc


def main():
    b = D.load_elliptic("data")
    n = b.num_nodes
    x_local = b.x_local.numpy()
    x_agg = b.x_agg.numpy()
    past = neighbour_mean(b.edge_index, x_local, n)
    outgoing = neighbour_mean(b.edge_index.flip(0), x_local, n)

    rng = np.random.default_rng(11)
    rows = []
    for source_name, source in (("past_incoming", past), ("outgoing_same_time", outgoing),
                                ("permuted", past[rng.permutation(n)])):
        r2s = []
        corrs = []
        for j in range(x_agg.shape[1]):
            tr, te = train_test_split(np.arange(n), test_size=0.25, random_state=0)
            m = Ridge(alpha=1.0)
            m.fit(source[tr], x_agg[tr, j])
            r2s.append(m.score(source[te], x_agg[te, j]))
            pred = m.predict(source[te])
            corrs.append(np.corrcoef(pred, x_agg[te, j])[0, 1])
        rows.append({"source": source_name, "mean_r2": float(np.mean(r2s)),
                     "median_r2": float(np.median(r2s)),
                     "mean_abs_corr": float(np.mean(np.abs(corrs))),
                     "n_columns": x_agg.shape[1]})
    out = pd.DataFrame(rows)
    out.to_csv("runs_elliptic/analysis_lfeat.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))
    print("written runs_elliptic/analysis_lfeat.csv")


if __name__ == "__main__":
    main()

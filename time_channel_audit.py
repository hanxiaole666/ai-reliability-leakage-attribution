#!/usr/bin/env python3
"""Audit whether the time step enters P4-LOCAL through explicit or encoded features.

The loader stores the raw time-step column separately from f1..f93, so P4-LOCAL
does not contain an explicit time index. This check records that fact and tests
how much period information remains inside the 93 local feature columns.

Time complexity: O(ND) for correlations plus O(ND^2) for one Ridge fit with
D=93 fixed features, hence effectively O(N). Memory is O(ND).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
FEAT = ROOT / "data" / "elliptic_txs_features.csv"
OUT = ROOT / "runs_elliptic" / "analysis_time_feature_check.csv"
LOCAL_DIM = 93


def main() -> None:
    data = pd.read_csv(FEAT, header=None, dtype={0: "int64", 1: "int64"})
    time = data[1].to_numpy(dtype=float)
    local = data.iloc[:, 2:2 + LOCAL_DIM].to_numpy(dtype=float)

    correlations = np.array([
        np.corrcoef(local[:, j], time)[0, 1] if np.std(local[:, j]) > 0 else 0.0
        for j in range(LOCAL_DIM)
    ])
    max_corr = float(np.nanmax(np.abs(correlations)))
    argmax = int(np.nanargmax(np.abs(correlations))) + 1

    tr, te = train_test_split(np.arange(len(time)), test_size=0.25,
                              random_state=0, stratify=time)
    model = Ridge(alpha=1.0).fit(local[tr], time[tr])
    r2 = float(model.score(local[te], time[te]))

    rows = [
        {"check": "time_step_column_in_x_local", "value": 0,
         "detail": "raw time_step is separate from f1..f93; kept in bundle.time"},
        {"check": "time_equals_f1", "value": float(np.mean(time == local[:, 0])),
         "detail": "fraction of rows where time_step equals f1"},
        {"check": "max_abs_corr_f1_f93_with_time", "value": max_corr,
         "detail": f"argmax local column f{argmax}"},
        {"check": "ridge_r2_predict_time_from_local", "value": r2,
         "detail": "Ridge on 93 local features, 75/25 split"},
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

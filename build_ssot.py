#!/usr/bin/env python3
"""Build the single source of truth table for manuscript numbers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine import Ledger

LEDGER = Ledger("runs_elliptic")


def get(exp_id, metric="pr_auc"):
    objs = [o for o in LEDGER.load_results(exp_id) if o.get("completed")]
    return {
        "n": len(objs),
        "mean": float(np.mean([o["metrics"][metric] for o in objs])),
        "sd": float(np.std([o["metrics"][metric] for o in objs], ddof=1)) if len(objs) > 1 else 0.0,
    }


def main():
    keys = [
        "E1_P1_sage", "E1_P4_sage", "E1_P1_xgb", "E1_P4_xgb",
        "E17_P2b_sage", "E17_P2b_xgb", "E18_train_only_graphstats",
        "E18_test_leak_graphstats", "E16_sage_LOCAL", "E16_racsagev2_LOCAL", "E2_xgb",
    ]
    rows = []
    for k in keys:
        r = get(k)
        r["exp_id"] = k
        rows.append(r)
    frame = pd.DataFrame(rows)[["exp_id", "n", "mean", "sd"]]
    frame.to_csv("runs_elliptic/analysis_ssot.csv", index=False, encoding="utf-8-sig")
    print(frame.round(4).to_string(index=False))
    print("written runs_elliptic/analysis_ssot.csv")


if __name__ == "__main__":
    main()

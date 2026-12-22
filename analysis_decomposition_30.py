#!/usr/bin/env python3
"""TCL decomposition under the 30-epoch robustness budget (E22)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine import Ledger

L = Ledger("runs_elliptic")


def load(exp):
    return {int(o["config"]["seed"]): o["metrics"]["pr_auc"]
            for o in L.load_results(exp) if o.get("completed")}


def diff(a, b):
    A, B = load(a), load(b)
    seeds = sorted(set(A) & set(B))
    d = np.asarray([A[s] - B[s] for s in seeds], dtype=float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(0)
    boot = [float(np.mean(rng.choice(d, size=len(d), replace=True))) for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return len(seeds), float(np.mean(d)), float(lo), float(hi)


def main():
    pairs = {
        "random_vs_block_random_same_prior": ("E22_P1_sage", "E24_P2b_sage"),
        "TCL_plus_prior": ("E24_P2b_sage", "E24_P4_sage"),
        "total_gap": ("E22_P1_sage", "E24_P4_sage"),
    }
    rows = []
    for name, (a, b) in pairs.items():
        r = diff(a, b)
        if r:
            rows.append({"component": name, "n_seeds": r[0], "delta_mean": r[1],
                         "ci_low": r[2], "ci_high": r[3]})
    out = pd.DataFrame(rows)
    out.to_csv("runs_elliptic/analysis_decomposition_30.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

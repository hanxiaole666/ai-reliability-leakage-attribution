#!/usr/bin/env python3
"""Four-term descriptive decomposition of the evaluation gap."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as E
from src.engine import Ledger

L = Ledger("runs_elliptic")


def load(exp):
    return {int(o["config"]["seed"]): o for o in L.load_results(exp) if o.get("completed")}


def paired(a_id, b_id):
    a, b = load(a_id), load(b_id)
    seeds = sorted(set(a) & set(b))
    diffs = [a[s]["metrics"]["pr_auc"] - b[s]["metrics"]["pr_auc"] for s in seeds]
    rng = np.random.default_rng(0)
    boot = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True)))
            for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return len(seeds), float(np.mean(diffs)), float(lo), float(hi)


def prior(exp):
    objs = load(exp)
    return float(np.mean([np.mean(np.asarray(o["test_y"]) == 1) for o in objs.values()]))


def main():
    pairs = {
        "random_vs_time_block_random (same prior)": ("E1_P1_sage", "E17_P2b_sage"),
        "time_block_random_vs_chrono (prior + extrapolation)": ("E17_P2b_sage", "E19_P4_sage"),
        "within_step_txid_proxy (same chrono split)": ("E19_P4_sage", "E19_P5_sage"),
        "random_vs_chrono_full_gap": ("E1_P1_sage", "E19_P4_sage"),
    }
    rows = []
    for name, (a, b) in pairs.items():
        n, d, lo, hi = paired(a, b)
        rows.append({"component": name, "a": a, "b": b, "n_seeds": n,
                     "delta_mean": d, "ci_low": lo, "ci_high": hi,
                     "prior_a": prior(a), "prior_b": prior(b)})
    out = pd.DataFrame(rows)
    out.to_csv("runs_elliptic/analysis_decomposition.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

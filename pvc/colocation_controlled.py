# -*- coding: utf-8 -*-
"""R1-M4 clean co-location contrast.

Problem: in the manuscript, P2b (block-random) and P4 (chronological) differ in
test prior AND scored node population AND co-location. That confounds the claim
that co-location dominates.

This analysis holds the evaluation window fixed to steps 38..49 (the P4 test
window) and uses P2b predictions restricted to those same steps. The test prior
becomes nearly identical (0.06395 vs 0.06310). The only remaining difference is
that P2b's training set included same-period neighbours of these nodes, while
P4's did not. The PR-AUC contrast is therefore a cleaner co-location estimate.

Pure re-analysis of released per-seed probabilities. No retraining.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import evaluate as E  # noqa: E402


P4_STEPS = set(range(38, 50))


def load(runs: str, exp: str, seed: int) -> Dict:
    p = os.path.join(runs, exp, f"seed_{seed}.json")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def window_metrics(y, prob, time, steps) -> Dict:
    mask = np.isin(np.asarray(time), list(steps))
    yy = np.asarray(y)[mask]
    pp = np.asarray(prob)[mask]
    if len(np.unique(yy)) < 2:
        return {"n": len(yy), "prior": float(yy.mean()), "pr_auc": float("nan")}
    return {
        "n": len(yy),
        "prior": float(yy.mean()),
        "pr_auc": float(E.metrics(yy, pp)["pr_auc"]),
    }


def run(runs: str, out_dir: str, models=("sage", "xgb"), n_seeds: int = 10) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    rows: List[dict] = []
    for model in models:
        for s in range(n_seeds):
            try:
                p4 = load(runs, f"E17_P4_{model}", s)
                p2b = load(runs, f"E17_P2b_{model}", s)
            except FileNotFoundError:
                continue
            m_p4 = window_metrics(p4["test_y"], p4["test_prob"], p4["test_time"], P4_STEPS)
            m_p2b = window_metrics(p2b["test_y"], p2b["test_prob"], p2b["test_time"], P4_STEPS)
            rows.append({
                "model": model, "seed": s,
                "p4_window_pr_auc": m_p4["pr_auc"], "p4_window_prior": m_p4["prior"],
                "p2b_window_pr_auc": m_p2b["pr_auc"], "p2b_window_prior": m_p2b["prior"],
                "co_location_delta": m_p2b["pr_auc"] - m_p4["pr_auc"],
                "prior_gap": abs(m_p2b["prior"] - m_p4["prior"]),
                "n_p4": m_p4["n"], "n_p2b": m_p2b["n"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "colocation_controlled.csv"), index=False, encoding="utf-8-sig")
    return df


def summarize(df: pd.DataFrame, out_dir: str):
    out = []
    for model, g in df.groupby("model"):
        d = g["co_location_delta"].values
        out.append({
            "model": model, "n_seeds": len(g),
            "p4_window_prior": g["p4_window_prior"].mean(),
            "p2b_window_prior": g["p2b_window_prior"].mean(),
            "prior_gap": g["prior_gap"].mean(),
            "p4_window_pr_auc": g["p4_window_pr_auc"].mean(),
            "p2b_window_pr_auc": g["p2b_window_pr_auc"].mean(),
            "co_location_delta_mean": d.mean(),
            "co_location_delta_sd": d.std(ddof=1),
        })
    sdf = pd.DataFrame(out)
    sdf.to_csv(os.path.join(out_dir, "colocation_controlled_summary.csv"), index=False, encoding="utf-8-sig")
    return sdf


if __name__ == "__main__":
    runs = sys.argv[1] if len(sys.argv) > 1 else "runs_elliptic"
    out = sys.argv[2] if len(sys.argv) > 2 else "runs_elliptic/pva"
    df = run(runs, out)
    print(summarize(df, out).round(5).to_string(index=False))

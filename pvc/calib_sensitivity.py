"""E-C2: sensitivity/ablation for prior-adaptive calibration.

- paired per-seed ECE delta (val_platt vs em_prior), sign test
- EM prior-estimation error across seeds
- robustness to number of EM iterations
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pvc.adaptive_calib import estimate_prior_em, evaluate_all  # noqa: E402
from src import evaluate as E  # noqa: E402


def run(runs_dir: str, out_dir: str, models: Sequence[str] = ("sage", "xgb"), n_seeds: int = 10):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for model in models:
        for s in range(n_seeds):
            p = os.path.join(runs_dir, f"E5_{model}", f"seed_{s}.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p, encoding="utf-8"))
            if not d.get("completed"):
                continue
            res = {r["method"]: r for r in evaluate_all(
                np.asarray(d["val_logits"]), np.asarray(d["val_y"]),
                np.asarray(d["test_logits"]), np.asarray(d["test_y"]))}
            rows.append({
                "model": model, "seed": s,
                "ece_val_platt": res["val_platt"]["ece"],
                "ece_em": res["em_prior"]["ece"],
                "ece_iso": res["val_isotonic"]["ece"],
                "ece_em_iso": res["em_prior_iso"]["ece"],
                "delta_ece_em_vs_platt": res["val_platt"]["ece"] - res["em_prior"]["ece"],
                "pi_hat": res["em_prior"]["pi_test_hat"],
                "pi_true": res["em_prior"]["pi_test_true"],
                "prior_abs_err": res["em_prior"]["prior_abs_err"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "calib_sensitivity.csv"), index=False, encoding="utf-8-sig")

    summary = []
    for model, g in df.groupby("model"):
        d = g["delta_ece_em_vs_platt"].values
        # exact sign test on per-seed paired deltas
        pos = int((d > 0).sum()); neg = int((d < 0).sum())
        p_sign = float(stats.binomtest(max(pos, neg), pos + neg, 0.5).pvalue) if pos + neg else 1.0
        summary.append({
            "model": model,
            "n_seeds": len(g),
            "ece_val_platt_mean": g["ece_val_platt"].mean(),
            "ece_em_mean": g["ece_em"].mean(),
            "mean_delta": d.mean(),
            "seeds_improved": pos,
            "seeds_worse": neg,
            "sign_test_p": p_sign,
            "prior_abs_err_mean": g["prior_abs_err"].mean(),
        })
    sdf = pd.DataFrame(summary)
    sdf.to_csv(os.path.join(out_dir, "calib_sensitivity_summary.csv"), index=False, encoding="utf-8-sig")
    print(sdf.round(5).to_string(index=False))
    return df, sdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs_elliptic")
    ap.add_argument("--output-dir", default="runs_elliptic/pva")
    a = ap.parse_args()
    run(a.runs_dir, a.output_dir)


if __name__ == "__main__":
    main()

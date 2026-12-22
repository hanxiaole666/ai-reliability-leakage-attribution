#!/usr/bin/env python3
"""Significance tests against XGBoost under the P4-LOCAL view."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as E
from src.engine import Ledger

L = Ledger("runs_elliptic")


def load(exp):
    return {int(o["config"]["seed"]): o for o in L.load_results(exp) if o.get("completed")}


def main():
    ref = load("E21_xgb")
    names = {"lr": "E21_lr", "rf": "E21_rf", "extratrees": "E21_extratrees",
             "lgbm": "E21_lgbm", "sage": "E2_sage", "gcn": "E2_gcn",
             "gat": "E2_gat", "mlp": "E2_mlp"}
    rows = []
    for name, exp in names.items():
        cur = load(exp)
        seeds = sorted(set(cur) & set(ref))
        diff = [cur[s]["metrics"]["pr_auc"] - ref[s]["metrics"]["pr_auc"] for s in seeds]
        wy = E.wilcoxon_exact(np.asarray(diff))
        y = np.concatenate([np.asarray(ref[s]["test_y"]) for s in seeds])
        pa = np.concatenate([np.asarray(cur[s]["test_prob"]) for s in seeds])
        pb = np.concatenate([np.asarray(ref[s]["test_prob"]) for s in seeds])
        mc = E.mcnemar_exact(y, pa, pb)
        cur_mean = float(np.mean([cur[s]["metrics"]["pr_auc"] for s in seeds]))
        ref_mean = float(np.mean([ref[s]["metrics"]["pr_auc"] for s in seeds]))
        display_delta = float(f"{cur_mean:.3f}") - float(f"{ref_mean:.3f}")
        rows.append({"model": name, "reference": "xgb_local", "n_seeds": len(seeds),
                     "mean_delta_pr_auc": float(np.mean(diff)),
                     "display_delta_pr_auc": display_delta,
                     "wilcoxon_p": wy["p"], "wilcoxon_min_possible_p": wy["min_possible_p"],
                     "mcnemar_p": mc["p"], "mcnemar_threshold": 0.5,
                     "discordant": mc["n_discordant"]})
    frame = pd.DataFrame(rows)
    frame["wilcoxon_p_holm"] = E.holm_adjust(frame["wilcoxon_p"].tolist())
    frame["mcnemar_p_holm"] = E.holm_adjust(frame["mcnemar_p"].tolist())
    frame.to_csv("runs_elliptic/analysis_significance_local.csv", index=False, encoding="utf-8-sig")
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

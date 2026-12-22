#!/usr/bin/env python3
"""Prevalence-aware stratified aggregator for per-time-step PR-AUC.

This is the evolved version of ``timestep_curve.py``. Instead of reporting only
an unweighted macro mean over steps, it computes three distinct quantities from
the same result files:

1. pooled PR-AUC over all test nodes (the endpoint reported in Table II),
2. macro PR-AUC over time steps (the per-step curve), and
3. illicit-count-weighted step PR-AUC.

PR-AUC is nonlinear in prevalence, so (2) is not a decomposition of (1). The
aggregator also emits the positive count per step, which makes small-sample
steps explicit.

Time complexity: for K seeds, M models, N test rows and S steps, building the
strata is O(KMN); sorting scores inside each stratum costs
O(KM * sum_s N_s log N_s). Memory is O(N + S) per (seed, model) plus O(S)
for the released summary. S <= 49 here, so the stratification overhead is
constant in practice.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.engine import Ledger

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "submission" / "tifs" / "figures"
OUT = ROOT / "runs_elliptic"
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

MODELS = (
    ("E1_P4_sage", "P4_GraphSAGE", "#4C72B0"),
    ("E1_P4_xgb", "P4_XGBoost", "#C44E52"),
)

plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300,
                     "pdf.fonttype": 42})


def one_seed(o: dict) -> tuple[pd.DataFrame, float, float, float]:
    df = pd.DataFrame({
        "step": np.asarray(o["test_time"], dtype=int),
        "y": np.asarray(o["test_y"], dtype=int),
        "p": np.asarray(o["test_prob"], dtype=float),
    })
    pooled = float(average_precision_score(df.y, df.p))
    rows = []
    for step, g in df.groupby("step", sort=True):
        n_pos = int(g.y.sum())
        ap = float(average_precision_score(g.y, g.p)) if g.y.nunique() > 1 else float("nan")
        rows.append((int(step), n_pos, ap))
    strata = pd.DataFrame(rows, columns=["step", "n_illicit", "pr_auc"])
    valid = strata.dropna(subset=["pr_auc"])
    macro = float(valid.pr_auc.mean())
    weighted = float(np.average(valid.pr_auc, weights=valid.n_illicit))
    return strata, pooled, macro, weighted


def aggregate(exp_id: str) -> dict:
    ledger = Ledger(str(OUT))
    results = [o for o in ledger.load_results(exp_id) if o.get("completed")]
    if not results:
        raise RuntimeError(f"No completed results for {exp_id}")
    per_step = []
    pooled, macro, weighted = [], [], []
    count_signatures = []
    for o in results:
        strata, p, m, w = one_seed(o)
        pooled.append(p); macro.append(m); weighted.append(w)
        count_signatures.append(tuple(strata[["step", "n_illicit"]].itertuples(index=False, name=None)))
        per_step.append(strata.set_index("step").pr_auc)
    same_counts = all(sig == count_signatures[0] for sig in count_signatures)
    counts = pd.DataFrame(count_signatures[0], columns=["step", "n_illicit"]).set_index("step")
    curve = pd.concat(per_step, axis=1).mean(axis=1).rename(exp_id)
    return {
        "curve": curve,
        "counts": counts,
        "pooled": float(np.mean(pooled)),
        "macro": float(np.mean(macro)),
        "weighted": float(np.mean(weighted)),
        "same_counts": bool(same_counts),
    }


def main() -> None:
    curves, tables, summaries = {}, [], []
    for exp_id, label, _ in MODELS:
        a = aggregate(exp_id)
        curves[label] = a["curve"]
        tables.append(a["counts"].rename(columns={"n_illicit": "n_illicit"}))
        tables[-1][exp_id] = a["curve"]
        summaries.append({"model": label, "pooled_mean": a["pooled"],
                          "step_macro_mean": a["macro"],
                          "illicit_weighted_mean": a["weighted"],
                          "same_counts_all_seeds": a["same_counts"]})

    # Figure: dashed boundary at 42.5, with a visually smaller annotation.
    fig, ax = plt.subplots(figsize=(3.5, 1.8), constrained_layout=True)
    for exp_id, label, color in MODELS:
        xs = curves[label].index.to_numpy()
        ys = curves[label].to_numpy()
        ax.plot(xs, ys, "o-", label=label, color=color, ms=3.5)
    ax.axvline(42.5, color="0.4", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Time step (chronological test window)")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1)
    ax.set_xticks([38, 40, 42, 44, 46, 48])
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(axis="both", labelsize=9)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.savefig(FIG / "timestep_pr.pdf", bbox_inches="tight")
    plt.close(fig)

    counts = tables[0][["n_illicit"]].copy()
    counts["P4_GraphSAGE"] = curves["P4_GraphSAGE"].reindex(counts.index)
    counts["P4_XGBoost"] = curves["P4_XGBoost"].reindex(counts.index)
    counts.reset_index().to_csv(OUT / "analysis_timestep_pr.csv", index=False,
                                encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(OUT / "analysis_timestep_weighting.csv",
                                   index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summaries).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate TDSC figures from runs_elliptic/*.csv (no hand-typed numbers)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent.parent / "runs_elliptic"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
})


def fig_leakage():
    d = pd.read_csv(RUNS / "analysis_leakage.csv")
    g = d.groupby("protocol")[["sage_pr_auc", "xgb_pr_auc"]].mean()
    s = d.groupby("protocol")[["sage_pr_auc", "xgb_pr_auc"]].std()
    order = ["P1", "P2", "P3", "P4"]
    x = np.arange(len(order))
    w = 0.35
    fig, ax = plt.subplots(figsize=(3.5, 1.8), constrained_layout=True)
    ax.bar(x - w / 2, g.loc[order, "sage_pr_auc"], w, yerr=s.loc[order, "sage_pr_auc"],
           label="GraphSAGE", color="#4C72B0", capsize=3)
    ax.bar(x + w / 2, g.loc[order, "xgb_pr_auc"], w, yerr=s.loc[order, "xgb_pr_auc"],
           label="XGBoost", color="#C44E52", capsize=3)
    ax.set_xticks(x, order)
    ax.set_ylabel("Test PR-AUC")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIG / "leakage.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_calibration():
    d = pd.read_csv(RUNS / "analysis_calibration.csv")
    models = ["xgb", "sage"]
    fig, ax = plt.subplots(figsize=(3.5, 1.8), constrained_layout=True)
    for i, method in enumerate(("raw", "platt", "isotonic")):
        sub = d[d.method == method].set_index("model").loc[models]
        ax.bar(np.arange(2) + i * 0.26, sub.ece, 0.26, label=method)
    ax.set_xticks(np.arange(2) + 0.26, ["XGBoost", "GraphSAGE"])
    ax.set_ylabel("ECE")
    ax.set_ylim(0, 0.26)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIG / "calibration.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_leakage()
    fig_calibration()
    print("figures written to", FIG)

#!/usr/bin/env python3
"""Generate TIFS extra figures from result JSON files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.engine import Ledger
from src import evaluate as E

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
ROOT = HERE.parent.parent
LEDGER = Ledger(str(ROOT / "runs_elliptic"))

plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300,
                     "pdf.fonttype": 42, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})


def convergence():
    objs = [o for o in LEDGER.load_results("E2_sage") if o.get("completed")]
    fig, ax = plt.subplots(figsize=(3.5, 1.8), constrained_layout=True)
    for seed, o, color in zip((0, 1, 2), objs[:3], ("#1f77b4", "#ff7f0e", "#2ca02c")):
        h = o.get("history", [])
        if h:
            y = [x.get("valid_pr_auc", np.nan) for x in h]
            ax.plot([x.get("epoch", i + 1) for i, x in enumerate(h)], y,
                    marker="o", ms=3, color=color, label=f"seed {seed}")
    ax.axvline(5, color="gray", ls="--", lw=0.8)
    ax.set_ylim(0.78, 0.92)
    ax.set_yticks([0.8, 0.9])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation PR-AUC", labelpad=6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.savefig(FIG / "convergence.pdf", bbox_inches="tight")
    plt.close(fig)


def reliability():
    objs = [o for o in LEDGER.load_results("E5_sage") if o.get("completed")]
    obj = objs[0]
    y = np.asarray(obj["test_y"])
    raw = np.asarray(obj["test_prob"])
    a, b = E.fit_platt(np.asarray(obj["val_logits"]), np.asarray(obj["val_y"]))
    platt = E.apply_platt(np.asarray(obj["test_logits"]), a, b)
    fig, ax = plt.subplots(figsize=(3.5, 1.8), constrained_layout=True)
    for tag, prob, color in (("raw", raw, "#C44E52"), ("Platt", platt, "#4C72B0")):
        bins = np.linspace(0, 1, 16)
        idx = np.clip(np.digitize(prob, bins) - 1, 0, 14)
        xs, ys = [], []
        for i in range(15):
            m = idx == i
            if m.sum():
                xs.append(float(prob[m].mean()))
                ys.append(float(y[m].mean()))
        ax.plot(xs, ys, "o-", label=tag, color=color, ms=4)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical frequency")
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.savefig(FIG / "reliability.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    convergence()
    reliability()
    print("extra figures written")

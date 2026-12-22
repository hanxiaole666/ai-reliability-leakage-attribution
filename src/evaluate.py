"""Operational metrics, calibration, and temporal block bootstrap inference."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ece(y: np.ndarray, prob: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(float(prob[mask].mean()) - float(y[mask].mean()))
    return float(total)


def recall_at_precision(y: np.ndarray, prob: np.ndarray, target: float = 0.9) -> float:
    order = np.argsort(-prob)
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    valid = np.flatnonzero(precision >= target)
    if len(valid) == 0:
        return 0.0
    k = int(valid[-1]) + 1
    return float(tp[k - 1] / max(1, y.sum()))


def metrics(y: np.ndarray, prob: np.ndarray, prefix: str = "") -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob).astype(float)
    pred = (prob >= 0.5).astype(int)
    out = {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "pr_auc": float("nan"),
        "roc_auc": float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, prob)),
        "ece": ece(y, prob),
        "recall_at_precision_0.9": recall_at_precision(y, prob, 0.9),
    }
    if len(np.unique(y)) > 1:
        out["pr_auc"] = float(average_precision_score(y, prob))
        out["roc_auc"] = float(roc_auc_score(y, prob))
    for k in (50, 100, 500):
        out[f"precision_at_{k}"] = float(y[np.argsort(-prob)[:k]].mean()) if len(y) >= k else float("nan")
    return {f"{prefix}{k}": v for k, v in out.items()}


def fit_platt(val_logits: np.ndarray, val_y: np.ndarray) -> Tuple[float, float]:
    """Platt scaling on validation logits only; returns (a, b)."""
    z = np.clip(np.asarray(val_logits, dtype=float).reshape(-1, 1), -30, 30)
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    clf.fit(z, np.asarray(val_y).astype(int))
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * np.asarray(logits, dtype=float) + b, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def fit_isotonic(val_prob: np.ndarray, val_y: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(np.asarray(val_prob), np.asarray(val_y))
    return iso


def paired_block_bootstrap(
    y: np.ndarray,
    time: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    seed: int = 0,
    n_boot: int = 2000,
) -> Dict[str, float]:
    """Resample whole time blocks (not nodes) and compute paired ΔPR-AUC.

    Returns distribution for (a - b). Positive means model a is better.
    """
    y = np.asarray(y).astype(int)
    time = np.asarray(time)
    blocks = [np.flatnonzero(time == t) for t in np.unique(time)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        idx = np.concatenate([blocks[i] for i in chosen])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        try:
            a = average_precision_score(yy, prob_a[idx])
            b = average_precision_score(yy, prob_b[idx])
        except ValueError:
            continue
        diffs.append(a - b)
    if not diffs:
        return {"delta_mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    arr = np.asarray(diffs)
    return {
        "delta_mean": float(arr.mean()),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "n_boot_valid": int(len(arr)),
    }


def wilcoxon_exact(differences: Sequence[float]) -> Dict[str, float]:
    """Exact two-sided signed-rank test. n=5 cannot reach p<0.05."""
    from scipy import stats
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return {"n": 0, "p": float("nan"), "min_possible_p": float("nan")}
    n = len(d)
    if n > 50:
        result = stats.wilcoxon(d, alternative="two-sided", method="approx")
    else:
        result = stats.wilcoxon(d, alternative="two-sided", method="exact")
    return {"n": int(n), "p": float(result.pvalue), "min_possible_p": float(2.0 / (2 ** n))}


def mcnemar_exact(y: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
                  threshold: float = 0.5) -> Dict[str, float]:
    """Exact binomial McNemar test on paired classification errors."""
    from scipy import stats
    y = np.asarray(y).astype(int)
    a = (np.asarray(prob_a) >= threshold).astype(int)
    b = (np.asarray(prob_b) >= threshold).astype(int)
    n01 = int(np.sum((a == 1) & (b == 0)))
    n10 = int(np.sum((a == 0) & (b == 1)))
    n = n01 + n10
    if n == 0:
        return {"n_discordant": 0, "p": 1.0, "a_only_errors": n01, "b_only_errors": n10}
    p = float(stats.binomtest(n01, n, 0.5, alternative="two-sided").pvalue)
    return {"n_discordant": n, "p": p, "a_only_errors": n01, "b_only_errors": n10}


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (n - rank) * p[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted

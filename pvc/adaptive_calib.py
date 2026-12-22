"""Route B (M4) -- Prior-adaptive calibration under temporal prior shift.

Problem: validation-only calibration cuts GNN ECE 0.22 -> 0.03, but under prior
shift (val prior 0.148 -> test prior 0.063) it only reaches 0.124 (best-case with
the TRUE test prior). We ask whether a TEST-LABEL-FREE method can approach that.

Methods (all fit only on validation data + unlabeled test scores):
  raw               -- no calibration
  val_platt         -- Platt on validation logits (existing baseline)
  val_isotonic      -- isotonic on validation probs (existing baseline)
  em_prior          -- val Platt -> estimate p(s|y) -> EM on unlabeled test scores
                       to estimate test prior -> Bayes prior correction (SLD-style)
  em_prior_iso      -- val isotonic -> EM prior correction on isotonic scores
  importance        -- val Platt + explicit importance weights using EM-estimated prior

Honesty: EM prior estimation uses ONLY test features/scores, never test labels.
test_y is used exclusively for EVALUATION, never for fitting. This is the key
difference from the manuscript's "best-case prior_reweighted" (which uses the
true test prior computed from labels).

Runtime: O(N_test * (I*K + bins)) with I<=100 EM iters, K=2 classes.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import evaluate as E  # noqa: E402


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=float), -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def prior_correction(p: np.ndarray, pi_source: float, pi_target: float) -> np.ndarray:
    """Bayes prior shift: convert scores from source-prior to target-prior odds."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    odds = p / (1 - p)
    odds *= (pi_target / (1 - pi_target)) / (pi_source / (1 - pi_source))
    return odds / (1 + odds)


def estimate_prior_em(p_source_model: np.ndarray, pi_source: float,
                      n_iter: int = 100, tol: float = 1e-8) -> Tuple[float, List[float]]:
    """SLD-style EM estimate of target prior from unlabeled target scores.

    p_source_model(x) is a posterior fitted under source prior pi_source. We
    invert it to class-conditional densities p(x|y=k) via Bayes, then run EM:
      E-step: responsibilities r_i = pi_k * p(x_i|y=k) / sum_j pi_j p(x_i|y=j)
      M-step: pi_k = mean(r_i)
    Uses only unlabeled scores -- no target labels.
    """
    s = np.clip(np.asarray(p_source_model, dtype=float), 1e-6, 1 - 1e-6)
    # invert posterior to likelihood ratio under source prior
    lr = (s / (1 - s)) * ((1 - pi_source) / pi_source)  # = p(x|1)/p(x|0)
    pi = float(pi_source)
    trace = []
    for _ in range(n_iter):
        r1 = pi * lr
        r0 = (1 - pi)
        denom = r1 + r0
        resp1 = r1 / denom
        new_pi = float(np.clip(resp1.mean(), 1e-4, 1 - 1e-4))
        trace.append(new_pi)
        if abs(new_pi - pi) < tol:
            pi = new_pi
            break
        pi = new_pi
    return pi, trace


def evaluate_all(val_logits: np.ndarray, val_y: np.ndarray,
                 test_logits: np.ndarray, test_y: np.ndarray,
                 bins: int = 15) -> List[dict]:
    """Fit all calibrators on validation only; evaluate on test (labels for metrics only)."""
    val_y = np.asarray(val_y).astype(int)
    test_y = np.asarray(test_y).astype(int)
    pi_val = float(val_y.mean())
    pi_test_true = float(test_y.mean())

    # validation-only calibrators
    a, b = E.fit_platt(val_logits, val_y)
    p_val_platt = E.apply_platt(val_logits, a, b)
    p_test_platt = E.apply_platt(test_logits, a, b)

    iso = E.fit_isotonic(p_val_platt, val_y)
    p_test_iso = np.clip(iso.predict(p_test_platt), 0.0, 1.0)

    # EM-estimated test prior from UNLABELED test scores
    pi_hat, trace = estimate_prior_em(p_test_platt, pi_val)

    # candidates
    cands: Dict[str, np.ndarray] = {
        "raw": sigmoid(test_logits),
        "val_platt": p_test_platt,
        "val_isotonic": p_test_iso,
        # oracle upper bound (uses true test prior; reported as reference only)
        "oracle_prior": prior_correction(p_test_platt, pi_val, pi_test_true),
        # test-label-free proposals
        "em_prior": prior_correction(p_test_platt, pi_val, pi_hat),
        "em_prior_iso": prior_correction(p_test_iso, pi_val, pi_hat),
    }
    rows = []
    for name, p in cands.items():
        m = E.metrics(test_y, p)
        rows.append({
            "method": name,
            "brier": m["brier"],
            "ece": m["ece"],
            "pr_auc": m["pr_auc"],
            "pi_val": pi_val,
            "pi_test_true": pi_test_true,
            "pi_test_hat": pi_hat,
            "prior_abs_err": abs(pi_hat - pi_test_true),
        })
    return rows


def run_from_releases(runs_dir: str, models: Sequence[str] = ("sage", "xgb"),
                      n_seeds: int = 10, bins: int = 15) -> Tuple[object, object]:
    import pandas as pd
    all_rows: List[dict] = []
    em_trace = {}
    for model in models:
        for s in range(n_seeds):
            path = os.path.join(runs_dir, f"E5_{model}", f"seed_{s}.json")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            if not d.get("completed"):
                continue
            rows = evaluate_all(
                np.asarray(d["val_logits"]), np.asarray(d["val_y"]),
                np.asarray(d["test_logits"]), np.asarray(d["test_y"]), bins=bins,
            )
            for r in rows:
                r.update({"model": model, "seed": s})
            all_rows.extend(rows)
            em_trace[f"{model}_seed{s}"] = estimate_prior_em(
                E.apply_platt(np.asarray(d["test_logits"]),
                              *E.fit_platt(np.asarray(d["val_logits"]), np.asarray(d["val_y"]))),
                float(np.asarray(d["val_y"]).mean()),
            )[1]
    import pandas as pd
    df = pd.DataFrame(all_rows)
    return df, em_trace


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Prior-adaptive calibration")
    ap.add_argument("--runs-dir", default="runs_elliptic")
    ap.add_argument("--output-dir", default="runs_elliptic/pva")
    args = ap.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    df, traces = run_from_releases(args.runs_dir)
    df.to_csv(os.path.join(args.output_dir, "adaptive_calibration.csv"),
              index=False, encoding="utf-8-sig")
    # aggregate mean by method and model
    agg = df.groupby(["model", "method"])[["brier", "ece", "pr_auc", "prior_abs_err"]].mean()
    print(agg.round(4).to_string())
    agg.to_csv(os.path.join(args.output_dir, "adaptive_calibration_summary.csv"),
               encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

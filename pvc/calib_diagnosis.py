# -*- coding: utf-8 -*-
"""R1-M2 / AUD-02 / AUD-03 diagnosis for prior-adaptive calibration.

Three issues from mock review:
  1. Baseline mismatch: 0.124 was RAW + true-prior reweighting, not validation-only
     calibration. We place EM, val-Platt and oracle on the SAME prior-shift setting.
  2. XGBoost no-label EM (0.02025) beats oracle (0.02113). Is this binning noise or
     implicit regularisation? We run a bin-count sensitivity and a per-seed paired test.
  3. raw ECE discrepancy (0.2203 in Table VII vs 0.1768 in adaptive CSV). We compute
     both definitions from the same arrays and show the cause.

No retraining. Pure re-analysis of released per-seed logits/labels.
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
from pvc.adaptive_calib import sigmoid, estimate_prior_em, prior_correction  # noqa: E402
apply_platt = E.apply_platt


def per_seed(runs: str, model: str, seed: int) -> Dict | None:
    p = os.path.join(runs, f"E5_{model}", f"seed_{seed}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    if not d.get("completed"):
        return None
    return d


def all_variants(d: Dict, bins: int) -> Dict[str, float]:
    vl = np.asarray(d["val_logits"]); vy = np.asarray(d["val_y"]).astype(int)
    tl = np.asarray(d["test_logits"]); ty = np.asarray(d["test_y"]).astype(int)
    pi_v = float(vy.mean()); pi_t = float(ty.mean())
    a, b = E.fit_platt(vl, vy)
    p_val_platt = apply_platt(vl, a, b)          # validation scores, for fitting isotonic
    p_platt = apply_platt(tl, a, b)              # test scores
    p_raw = sigmoid(tl)
    pi_hat, _ = estimate_prior_em(p_platt, pi_v)
    iso = E.fit_isotonic(p_val_platt, vy)        # fit on validation only
    p_iso = np.clip(iso.predict(p_platt), 0.0, 1.0)
    ece = lambda p: E.ece(ty, p, bins=bins)
    return {
        "raw": ece(p_raw),
        "val_platt": ece(p_platt),
        "val_iso": ece(p_iso),
        "raw_oracle": ece(prior_correction(p_raw, pi_v, pi_t)),
        "raw_em": ece(prior_correction(p_raw, pi_v, pi_hat)),
        "platt_oracle": ece(prior_correction(p_platt, pi_v, pi_t)),
        "platt_em": ece(prior_correction(p_platt, pi_v, pi_hat)),
        "iso_em": ece(prior_correction(p_iso, pi_v, pi_hat)),
        "pi_val": pi_v, "pi_test": pi_t, "pi_hat": pi_hat,
    }


def run(runs: str, out_dir: str, models=("sage", "xgb"), n_seeds: int = 10):
    os.makedirs(out_dir, exist_ok=True)
    # (1) same-setting comparison at 15 bins
    rows: List[dict] = []
    for model in models:
        for s in range(n_seeds):
            d = per_seed(runs, model, s)
            if d is None:
                continue
            v = all_variants(d, bins=15)
            v.update({"model": model, "seed": s})
            rows.append(v)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "calib_baseline_unified.csv"), index=False, encoding="utf-8-sig")

    # (2) per-seed paired EM vs oracle on platt scores, sign test
    from scipy import stats
    sig = []
    for model, g in df.groupby("model"):
        diff = g["platt_oracle"] - g["platt_em"]  # >0 means EM better (lower ECE)
        pos = int((diff > 0).sum()); neg = int((diff < 0).sum())
        p = float(stats.binomtest(max(pos, neg), pos + neg, 0.5).pvalue) if pos + neg else 1.0
        sig.append({"model": model, "mean_oracle": g["platt_oracle"].mean(),
                    "mean_em": g["platt_em"].mean(),
                    "em_better_seeds": pos, "oracle_better_seeds": neg,
                    "mean_diff_oracle_minus_em": diff.mean(), "sign_p": p,
                    "pi_hat_err": (g["pi_hat"] - g["pi_test"]).abs().mean()})
    sdf = pd.DataFrame(sig)
    sdf.to_csv(os.path.join(out_dir, "calib_em_vs_oracle_paired.csv"), index=False, encoding="utf-8-sig")

    # (3) bin-count sensitivity for EM vs oracle (xgb reversal check)
    sens = []
    for bins in (5, 10, 15, 20, 30):
        for model in models:
            vals = []
            for s in range(n_seeds):
                d = per_seed(runs, model, s)
                if d is None:
                    continue
                v = all_variants(d, bins=bins)
                vals.append((v["platt_oracle"], v["platt_em"]))
            if not vals:
                continue
            a = np.array(vals)
            sens.append({"bins": bins, "model": model,
                         "oracle": a[:, 0].mean(), "em": a[:, 1].mean(),
                         "em_minus_oracle": (a[:, 1] - a[:, 0]).mean(),
                         "em_better_frac": float((a[:, 1] < a[:, 0]).mean())})
            # close arrays between iterations to avoid stale
            del vals, a
    sdf2 = pd.DataFrame(sens)
    sdf2.to_csv(os.path.join(out_dir, "calib_bin_sensitivity.csv"), index=False, encoding="utf-8-sig")

    # (4) raw ECE definition discrepancy: ECE on full test vs on windowed subset
    disc = []
    for model in models:
        d = per_seed(runs, model, 0)
        if d is None:
            continue
        vl = np.asarray(d["val_logits"]); vy = np.asarray(d["val_y"]).astype(int)
        tl = np.asarray(d["test_logits"]); ty = np.asarray(d["test_y"]).astype(int)
        disc.append({"model": model,
                     "test_raw_ece_15bin": E.ece(ty, sigmoid(tl), bins=15),
                     "val_raw_ece_15bin": E.ece(vy, sigmoid(vl), bins=15),
                     "test_prior": float(ty.mean()), "val_prior": float(vy.mean())})
    ddf = pd.DataFrame(disc)
    ddf.to_csv(os.path.join(out_dir, "calib_raw_ece_definitions.csv"), index=False, encoding="utf-8-sig")

    print("=== unified baselines (15 bins, mean) ===")
    print(df.groupby("model")[["raw", "val_platt", "raw_oracle", "platt_oracle", "platt_em", "iso_em"]].mean().round(5).to_string())
    print("\n=== EM vs oracle paired ===")
    print(sdf.round(5).to_string(index=False))
    print("\n=== bin sensitivity ===")
    print(sdf2.round(5).to_string(index=False))
    print("\n=== raw ECE definitions ===")
    print(ddf.round(5).to_string(index=False))
    return df, sdf, sdf2, ddf


if __name__ == "__main__":
    runs = sys.argv[1] if len(sys.argv) > 1 else "runs_elliptic"
    out = sys.argv[2] if len(sys.argv) > 2 else "runs_elliptic/pva"
    run(runs, out)

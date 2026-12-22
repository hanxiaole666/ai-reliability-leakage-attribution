#!/usr/bin/env python3
"""Best-case prior-shift reweighting of calibrated probabilities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import evaluate as E
from src.engine import Ledger

L = Ledger("runs_elliptic")


def reweight(p, source_prior, target_prior):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    odds = p / (1 - p)
    odds *= (target_prior / (1 - target_prior)) / (source_prior / (1 - source_prior))
    return odds / (1 + odds)


def main():
    rows = []
    for model in ("sage", "xgb"):
        objs = [o for o in L.load_results(f"E5_{model}") if o.get("completed")]
        if not objs:
            continue
        o = objs[0]
        yv = np.asarray(o["val_y"])
        yt = np.asarray(o["test_y"])
        pv = np.asarray(o["val_prob"])
        pt = np.asarray(o["test_prob"])
        sp, tp = float(np.mean(yv == 1)), float(np.mean(yt == 1))
        corr = reweight(pt, sp, tp)
        for tag, p in (("raw", pt), ("prior_reweighted", corr)):
            m = E.metrics(yt, p)
            rows.append({"model": model, "method": tag, "source_prior": sp,
                         "target_prior": tp, "brier": m["brier"], "ece": m["ece"]})
    frame = pd.DataFrame(rows)
    frame.to_csv("runs_elliptic/analysis_prior_shift_calibration.csv", index=False, encoding="utf-8-sig")
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

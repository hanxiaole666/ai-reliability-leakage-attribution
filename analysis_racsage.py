#!/usr/bin/env python3
"""Paired evaluation of the corrected RACSAGEv2 mechanism (M4)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate as E
from src.engine import Ledger

LEDGER = Ledger("runs_elliptic")


def load(exp_id):
    out = {}
    for obj in LEDGER.load_results(exp_id):
        if obj.get("completed"):
            out[int(obj["config"]["seed"])] = obj
    return out


def compare(a_id, b_id):
    a, b = load(a_id), load(b_id)
    seeds = sorted(set(a) & set(b))
    diffs = []
    for s in seeds:
        ya = np.asarray(a[s]["test_y"])
        yb = np.asarray(b[s]["test_y"])
        assert np.array_equal(ya, yb)
        boot = E.paired_block_bootstrap(
            ya, np.asarray(a[s]["test_time"]),
            np.asarray(a[s]["test_prob"]), np.asarray(b[s]["test_prob"]),
            seed=s, n_boot=300,
        )
        diffs.append(boot["delta_mean"])
    if not diffs:
        return None
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    wy = E.wilcoxon_exact(np.asarray(diffs))
    return {"a": a_id, "b": b_id, "n_seeds": len(seeds),
            "mean_delta": float(np.mean(diffs)), "ci_low": float(lo),
            "ci_high": float(hi), "wilcoxon_p": wy["p"],
            "wilcoxon_min_possible_p": wy["min_possible_p"]}


def main():
    rows = []
    for a, b in [
        ("E16_sage_LOCAL", "E16_racsagev2_LOCAL"),
        ("E16_sage_FULL", "E16_racsagev2_FULL_l0"),
        ("E16_sage_FULL", "E16_racsagev2_FULL_l05"),
        ("E16_sage_FULL", "E16_racsagev2_FULL_l2"),
    ]:
        r = compare(a, b)
        if r:
            rows.append(r)
    for exp in ("E16_sage_LOCAL", "E16_sage_FULL", "E16_racsagev2_LOCAL",
                "E16_racsagev2_FULL_l0", "E16_racsagev2_FULL_l05", "E16_racsagev2_FULL_l2"):
        objs = [o for o in LEDGER.load_results(exp) if o.get("completed")]
        pr = [o["metrics"]["pr_auc"] for o in objs]
        gm = [o.get("gate_mean", float("nan")) for o in objs]
        rows.append({"a": "summary", "b": exp, "n_seeds": len(objs),
                     "mean_delta": float(np.mean(pr)), "ci_low": float(np.std(pr)),
                     "ci_high": float(np.mean(gm)) if not np.isnan(np.mean(gm)) else float("nan"),
                     "wilcoxon_p": float("nan"), "wilcoxon_min_possible_p": float("nan")})
    frame = pd.DataFrame(rows)
    path = "runs_elliptic/analysis_racsage.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    print(frame.round(4).to_string(index=False))
    print("written", path)


if __name__ == "__main__":
    main()

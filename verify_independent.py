#!/usr/bin/env python3
"""Compare two independent run directories for identical completed cells."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("first")
    ap.add_argument("second")
    args = ap.parse_args()
    a = pd.read_csv(Path(args.first) / "summary.csv")
    b = pd.read_csv(Path(args.second) / "summary.csv")
    keys = ["exp_id", "seed"]
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"))
    diffs = {}
    for col in ("pr_auc", "roc_auc", "f1", "seconds"):
        if f"{col}_a" in merged and f"{col}_b" in merged:
            d = (merged[f"{col}_a"] - merged[f"{col}_b"]).abs()
            diffs[col] = {"max_abs_diff": float(d.max()), "exact_match_rate": float((d == 0).mean())}
    out = {
        "cells_first": len(a),
        "cells_second": len(b),
        "matched_cells": len(merged),
        "metrics": diffs,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if len(merged) > 0 and all(
        v["max_abs_diff"] == 0 for k, v in diffs.items() if k != "seconds"
    ) else 3


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""R3-M1 worked example: one real transaction through the PVC calculus.

Shows how A1 availability judgement + A2 interval change what may be claimed,
using a real Elliptic illicit transaction in the test window. No retraining.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pvc.calculus import Protocol, judge, channel_bounds  # noqa: E402


def build(data_dir: str, txid: int = 114648386) -> dict:
    f = pd.read_csv(os.path.join(data_dir, "elliptic_txs_features.csv"), header=None)
    c = pd.read_csv(os.path.join(data_dir, "elliptic_txs_classes.csv"))
    e = pd.read_csv(os.path.join(data_dir, "elliptic_txs_edgelist.csv"))
    row = f[f[0] == txid].iloc[0]
    t = int(row[1])
    label = str(c[c["txId"] == txid]["class"].iloc[0]).strip()
    deg = int(((e.iloc[:, 0] == txid) | (e.iloc[:, 1] == txid)).sum())
    # A1 facts: Elliptic has zero cross-step future edges, within-step order unknown,
    # aggregate direction unresolved, edge time recorded.
    facts = dict(cross_step_future_edges=0, within_step_order_known=False,
                 aggregate_direction="unresolved", edge_time_recorded=True)
    p1 = Protocol("P1", split="random", edge_policy="sym_all", view="FULL",
                  test_period_in_train=True, **facts)
    p4 = Protocol("P4", split="chronological", edge_policy="incoming_past_or_same",
                  view="LOCAL", test_period_in_train=False, **facts)
    return {
        "txId": txid, "time_step": t, "label": label, "in_out_degree": deg,
        "P1": judge(p1).to_dict(), "P4": judge(p4).to_dict(),
        "P1_bounds": channel_bounds(p1), "P4_bounds": channel_bounds(p4),
    }


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = os.path.join(root, "data")
    out = os.path.join(root, "runs_elliptic", "pva", "worked_example.json")
    ex = build(data)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(ex, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("txId", ex["txId"], "step", ex["time_step"], "label", ex["label"], "deg", ex["in_out_degree"])
    print("P1 verdict", ex["P1"]["verdict"], "violations", ex["P1"]["violations"])
    print("P4 verdict", ex["P4"]["verdict"], "violations", ex["P4"]["violations"])
    print("P4 split bound", ex["P4_bounds"]["split"], "feat bound", ex["P4_bounds"]["feat"])
    return ex


if __name__ == "__main__":
    main()

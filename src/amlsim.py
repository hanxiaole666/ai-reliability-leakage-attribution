"""Loader for the AMLSim 20K synthetic banking graph (independent second dataset).

Uses the released sample archive `20K_fanin200cycle200.tgz`: 20,000 accounts,
120,558 transactions, 1,803 fraud accounts, with fan-in and cycle typologies.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

from .data import AGG_DIM, LOCAL_DIM, Bundle, audit


def _neighbor_summary(edge_index: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    src, dst = edge_index
    acc = np.zeros((n, x.shape[1]), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    np.add.at(acc, dst, x[src])
    np.add.at(cnt, dst, 1.0)
    mask = cnt > 0
    acc[mask] /= cnt[mask, None]
    return acc.astype(np.float32)


def load_amlsim(data_dir: str) -> Bundle:
    root = Path(data_dir)
    if root.name == "20K_fanin200cycle200" and (root / "nodes.csv").exists():
        base = root
    else:
        candidates = [
            root / "sample" / "20K_fanin200cycle200",
            root / "20K_fanin200cycle200",
            root / "AMLSim" / "sample" / "20K_fanin200cycle200",
            root / "AMLSim" / "20K_fanin200cycle200",
        ]
        cand = next((p for p in candidates if (p / "nodes.csv").exists()), None)
        if cand is None:
            raise FileNotFoundError(f"AMLSim nodes.csv not found under {root}")
        base = cand

    nodes = pd.read_csv(base / "nodes.csv")
    tx = pd.read_csv(base / "transactions.csv")
    limit = int(os.environ.get("AMLSIM_LIMIT", "0") or 0)
    if limit and len(nodes) > limit:
        rng = np.random.default_rng(20261129)
        fraud = np.flatnonzero(nodes["isFraud"].to_numpy() == 1)
        licit = np.flatnonzero(nodes["isFraud"].to_numpy() == 0)
        take_licit = rng.choice(licit, size=max(0, limit - len(fraud)), replace=False)
        keep_nodes = np.sort(np.concatenate([fraud, take_licit]))
        nodes = nodes.iloc[keep_nodes].reset_index(drop=True)
        ids = set(nodes["nodeid"].astype(int).tolist())
        tx = tx[tx["sourceNodeId"].isin(ids) & tx["targetNodeId"].isin(ids)].reset_index(drop=True)
    node_ids = nodes["nodeid"].to_numpy()
    idx = {int(v): i for i, v in enumerate(node_ids)}
    n = len(node_ids)

    y = nodes["isFraud"].to_numpy(dtype=np.int64)
    # AMLSim has no unknown class; fraud label is complete.
    balance = nodes["init_balance"].to_numpy(dtype=np.float64)
    local4 = np.stack([
        balance,
        np.log1p(np.maximum(balance, 0)),
        balance / (1.0 + balance),
        np.abs(balance),
    ], axis=1).astype(np.float32)

    src_tx = tx["sourceNodeId"].to_numpy(dtype=np.int64)
    dst_tx = tx["targetNodeId"].to_numpy(dtype=np.int64)
    tx_time = tx["time"].to_numpy(dtype=np.int64)
    keep = np.isin(src_tx, node_ids) & np.isin(dst_tx, node_ids)
    src = np.asarray([idx[int(v)] for v in src_tx[keep]], dtype=np.int64)
    dst = np.asarray([idx[int(v)] for v in dst_tx[keep]], dtype=np.int64)
    tt = tx_time[keep]

    # Map simulator steps to 49 coarse time steps, matching the audit protocol.
    lo, hi = int(tt.min()), int(tt.max())
    t_edge = ((tt - lo) * 48 // max(1, hi - lo)).astype(np.int64) + 1
    first_time = np.full(n, hi, dtype=np.int64)
    np.minimum.at(first_time, dst, tt)
    t_node = ((first_time - lo) * 48 // max(1, hi - lo)).astype(np.int64) + 1
    t_node[np.isin(node_ids, src) & ~np.isin(node_ids, dst)] = \
        ((lo - lo) * 48 // max(1, hi - lo)) + 1

    edge_index = np.stack([src, dst], axis=0)
    agg4 = np.concatenate([
        _neighbor_summary(edge_index, local4, n),
        _neighbor_summary(edge_index[::-1], local4, n),
    ], axis=1)

    x_local = np.zeros((n, LOCAL_DIM), dtype=np.float32)
    x_local[:, :local4.shape[1]] = local4
    x_agg = np.zeros((n, AGG_DIM), dtype=np.float32)
    x_agg[:, :agg4.shape[1]] = agg4
    x_full = np.concatenate([x_local, x_agg], axis=1)

    ei = torch.from_numpy(edge_index)
    bundle = Bundle(
        x_full=torch.from_numpy(x_full),
        x_local=torch.from_numpy(x_local),
        x_agg=torch.from_numpy(x_agg),
        y=torch.from_numpy(y),
        time=torch.from_numpy(t_node),
        edge_index=ei,
        edge_index_sym=torch.cat([ei, ei.flip(0)], dim=1),
        source="amlsim",
    )
    extra: Dict[str, object] = {
        "synthetic": True,
        "source": "AMLSim 20K_fanin200cycle200",
        "transactions": int(len(tx)),
        "fraud_nodes": int((y == 1).sum()),
        "time_steps": 49,
        "independent_of_elliptic": True,
    }
    bundle.audit = audit(bundle, extra=extra)
    return bundle

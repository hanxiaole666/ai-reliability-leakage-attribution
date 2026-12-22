"""Data loading, canonical node indexing, temporal splits, and leakage checks.

Real Elliptic CSVs (public Kaggle dataset) have NO header in the feature file:
  elliptic_txs_features.csv: 203769 rows x 167 columns
      col 0 = txId, col 1 = time step (1..49), cols 2..166 = 165 features
      (first 93 local transaction features, last 72 one-hop aggregate features)
  elliptic_txs_classes.csv: header txId,class; class in {"1","2","unknown"}
  elliptic_txs_edgelist.csv: header txId1,txId2
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

LOCAL_DIM = 93
AGG_DIM = 72
FULL_DIM = LOCAL_DIM + AGG_DIM  # 165


@dataclass
class Bundle:
    """Canonical, index-stable graph container."""

    x_full: torch.Tensor          # (N, 165) float32
    x_local: torch.Tensor         # (N, 93) float32
    x_agg: torch.Tensor           # (N, 72) float32
    y: torch.Tensor               # (N,) int64: 1 illicit, 0 licit, -1 unknown
    time: torch.Tensor            # (N,) int64
    edge_index: torch.Tensor      # (2, E) int64, past-only (t_src <= t_dst)
    edge_index_sym: torch.Tensor  # (2, 2E) symmetrized, for GCN only
    source: str
    audit: Dict = field(default_factory=dict)
    local_dim: int = LOCAL_DIM
    agg_dim: int = AGG_DIM

    @property
    def num_nodes(self) -> int:
        return int(self.y.numel())

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.size(1))


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def files_present(data_dir: str) -> bool:
    names = [
        "elliptic_txs_features.csv",
        "elliptic_txs_classes.csv",
        "elliptic_txs_edgelist.csv",
    ]
    return all(os.path.getsize(os.path.join(data_dir, n)) > 0 for n in names if os.path.exists(os.path.join(data_dir, n))) and all(
        os.path.exists(os.path.join(data_dir, n)) for n in names
    )


def load_elliptic(data_dir: str) -> Bundle:
    """Load real Elliptic data with one canonical txId -> row-index mapping."""
    import pandas as pd

    feat_path = os.path.join(data_dir, "elliptic_txs_features.csv")
    cls_path = os.path.join(data_dir, "elliptic_txs_classes.csv")
    edge_path = os.path.join(data_dir, "elliptic_txs_edgelist.csv")
    for path in (feat_path, cls_path, edge_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    # CRITICAL: feature file has no header.
    features = pd.read_csv(feat_path, header=None, dtype={0: "int64", 1: "int64"})
    if features.shape[1] != FULL_DIM + 2:
        raise ValueError(f"Expected 167 columns in features, got {features.shape[1]}")
    features.columns = ["txId", "time_step"] + [f"f{i}" for i in range(1, FULL_DIM + 1)]

    classes = pd.read_csv(cls_path, dtype={"txId": "int64", "class": "string"})
    classes["class"] = classes["class"].astype(str).str.strip()

    # Canonical order: sort by txId once. Every other table is mapped to it.
    features = features.sort_values("txId").reset_index(drop=True)
    n = len(features)
    id_to_idx = {int(t): i for i, t in enumerate(features["txId"].tolist())}

    label_map = {"1": 1, "2": 0, "unknown": -1}
    raw_class = classes.drop_duplicates("txId").set_index("txId")["class"]
    joined = features["txId"].map(raw_class)
    tokens = joined.map(lambda v: str(v).strip() if pd.notna(v) else "unknown")
    bad = sorted(set(tokens.unique()) - set(label_map))
    if bad:
        raise ValueError(f"Unknown label tokens in classes file: {bad[:10]}")
    y = tokens.map(label_map).to_numpy(dtype=np.int64)

    x_full = torch.from_numpy(
        features[[f"f{i}" for i in range(1, FULL_DIM + 1)]].to_numpy(dtype=np.float32)
    )
    time = torch.from_numpy(features["time_step"].to_numpy(dtype=np.int64))
    y_t = torch.from_numpy(y)

    edges = pd.read_csv(edge_path)
    src_raw = edges.iloc[:, 0].map(id_to_idx)
    dst_raw = edges.iloc[:, 1].map(id_to_idx)
    valid = src_raw.notna() & dst_raw.notna()
    src = src_raw[valid].to_numpy(dtype=np.int64)
    dst = dst_raw[valid].to_numpy(dtype=np.int64)
    # Past-only mask: keep t_src <= t_dst. Equal-time edges are legitimate.
    keep = time.numpy()[src] <= time.numpy()[dst]
    src, dst = src[keep], dst[keep]
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0))
    edge_index_sym = torch.cat([edge_index, edge_index.flip(0)], dim=1)

    bundle = Bundle(
        x_full=x_full,
        x_local=x_full[:, :LOCAL_DIM].contiguous(),
        x_agg=x_full[:, LOCAL_DIM:].contiguous(),
        y=y_t,
        time=time,
        edge_index=edge_index,
        edge_index_sym=edge_index_sym,
        source="elliptic",
    )
    bundle.audit = audit(bundle, extra={
        "symmetrized_adds_reverse_edges": int(edge_index.size(1)),
        "protocol_note": ("P2 uses same-time symmetrised edges (incoming plus outgoing); "
                          "P3 uses incoming-only past-or-same-time edges. Their difference "
                          "is directional, not future-time leakage, because all measured "
                          "edges lie within one time step."),
        "feature_sha256": sha256(feat_path),
        "class_sha256": sha256(cls_path),
        "edge_sha256": sha256(edge_path),
        "raw_labels": {str(k): int(v) for k, v in classes["class"].value_counts().items()},
    })
    return bundle


def make_toy(n: int = 1500, num_steps: int = 16, seed: int = 0, leak: bool = True) -> Bundle:
    """Synthetic transaction graph that reproduces the four leakage channels.

    The 72 aggregate features are built from BOTH past and future neighbours,
    mimicking the published Elliptic aggregation convention. This makes the
    leakage-decomposition suite testable without licensed data.
    """
    rng = np.random.default_rng(seed)
    time = np.sort(rng.integers(1, num_steps + 1, size=n)).astype(np.int64)

    x_local = rng.standard_normal((n, LOCAL_DIM)).astype(np.float32)
    w = np.zeros(LOCAL_DIM, dtype=np.float32)
    w[:5] = [0.9, -0.7, 0.5, 0.4, -0.3]
    local_signal = x_local @ w

    src_list: List[int] = []
    dst_list: List[int] = []
    parents: List[List[int]] = [[] for _ in range(n)]
    children: List[List[int]] = [[] for _ in range(n)]
    for v in range(1, n):
        candidates = np.flatnonzero(time[:v] < time[v])
        k = min(len(candidates), int(rng.integers(0, 5)))
        if k > 0:
            chosen = rng.choice(candidates, size=k, replace=False)
            for p in chosen:
                p = int(p)
                src_list.append(p)
                dst_list.append(v)
                parents[v].append(p)
                children[p].append(v)

    # Forward-looking aggregate features: the deliberate leakage channel.
    x_agg = np.zeros((n, AGG_DIM), dtype=np.float32)
    half = AGG_DIM // 2
    for v in range(n):
        past = parents[v]
        fut = children[v] if leak else []
        if past:
            x_agg[v, :half] = x_local[past, :half].mean(axis=0)
        if fut:
            x_agg[v, half:] = x_local[fut, :half].mean(axis=0)

    drift = 0.12 * time.astype(np.float32)
    logit = local_signal + 0.55 * x_agg[:, :half].mean(axis=1) + drift + rng.normal(0, 0.45, n)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -12, 12)))
    y = (rng.random(n) < prob).astype(np.int64)
    unknown = rng.random(n) < 0.22
    y[unknown] = -1

    edge_index = torch.from_numpy(np.stack([src_list, dst_list], axis=0).astype(np.int64))
    bundle = Bundle(
        x_full=torch.from_numpy(np.concatenate([x_local, x_agg], axis=1)),
        x_local=torch.from_numpy(x_local),
        x_agg=torch.from_numpy(x_agg),
        y=torch.from_numpy(y),
        time=torch.from_numpy(time),
        edge_index=edge_index,
        edge_index_sym=torch.cat([edge_index, edge_index.flip(0)], dim=1),
        source="toy",
    )
    bundle.audit = audit(bundle, extra={"synthetic": True, "forward_aggregate_leak": bool(leak)})
    return bundle


def chronological_split(
    time: torch.Tensor,
    train_steps: int = 27,
    valid_steps: int = 10,
    test_steps: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = np.sort(np.unique(time.numpy()))
    if train_steps + valid_steps + test_steps > len(steps):
        raise ValueError("Not enough time steps for requested split")
    tr = set(steps[:train_steps].tolist())
    va = set(steps[train_steps:train_steps + valid_steps].tolist())
    te = set(steps[train_steps + valid_steps:train_steps + valid_steps + test_steps].tolist())
    t = time.numpy()
    return (
        np.flatnonzero(np.isin(t, list(tr))),
        np.flatnonzero(np.isin(t, list(va))),
        np.flatnonzero(np.isin(t, list(te))),
    )


def temporal_block_random_split(
    time: torch.Tensor, seed: int,
    train_steps: int = 27, valid_steps: int = 10, test_steps: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological time blocks, but random node assignment within each block.

    This controls for the test-set illicit prior and time-step distribution while
    breaking temporal extrapolation. It is used to separate split randomness from
    temporal drift in the leakage-attribution experiments.
    """
    steps = np.sort(np.unique(time.numpy()))
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    ranges = (
        (0, train_steps),
        (train_steps, train_steps + valid_steps),
        (train_steps + valid_steps, train_steps + valid_steps + test_steps),
    )
    for lo, hi in ranges:
        idx = rng.permutation(np.flatnonzero(np.isin(time.numpy(), steps[lo:hi])))
        a = int(0.55 * len(idx))
        b = int(0.75 * len(idx))
        tr.extend(idx[:a].tolist())
        va.extend(idx[a:b].tolist())
        te.extend(idx[b:].tolist())
    return np.asarray(tr), np.asarray(va), np.asarray(te)


def toy_split(time: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """55/20/25 split over whatever time steps the toy graph actually contains."""
    steps = np.sort(np.unique(time.numpy()))
    n = len(steps)
    if n < 3:
        raise ValueError("Toy graph needs at least 3 time steps")
    tr = max(1, int(round(0.55 * n)))
    va = max(1, int(round(0.20 * n)))
    te = max(1, n - tr - va)
    return chronological_split(time, train_steps=tr, valid_steps=va, test_steps=te)


def random_split(n: int, seed: int, ratios=(0.55, 0.20, 0.25)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    a = int(ratios[0] * n)
    b = int((ratios[0] + ratios[1]) * n)
    return order[:a], order[a:b], order[b:]


def causal_edges(edge_index: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    """Boolean mask of edges with t_src <= t_dst."""
    src, dst = edge_index[0], edge_index[1]
    return time[src] <= time[dst]


def audit(bundle: Bundle, extra: Optional[Dict] = None) -> Dict:
    y = bundle.y.numpy()
    t = bundle.time.numpy()
    result = {
        "source": bundle.source,
        "num_nodes": bundle.num_nodes,
        "num_edges": bundle.num_edges,
        "num_time_steps": int(len(np.unique(t))),
        "time_min": int(t.min()),
        "time_max": int(t.max()),
        "label_counts": {
            "illicit": int((y == 1).sum()),
            "licit": int((y == 0).sum()),
            "unknown": int((y == -1).sum()),
        },
        "edges_with_future_source": int((~causal_edges(bundle.edge_index, bundle.time)).sum()),
        "same_time_edges": int((t[bundle.edge_index[0].numpy()] == t[bundle.edge_index[1].numpy()]).sum()),
        "feature_dims": {"full": bundle.x_full.size(1), "local": bundle.local_dim,
                         "aggregate": bundle.agg_dim},
    }
    if extra:
        result.update(extra)
    return result


def _time_column(bundle: Bundle) -> torch.Tensor:
    t = bundle.time.to(torch.float32)
    denom = max(float(t.max().item()), 1.0)
    return (t / denom).unsqueeze(1)


def view_arrays(bundle: Bundle, view: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (numpy_features, aggregate_features) for the requested view."""
    if view in ("FULL", "FULL_TIME"):
        x = bundle.x_full.numpy()
        if view == "FULL_TIME":
            x = np.concatenate([x, _time_column(bundle).numpy()], axis=1)
        return x, bundle.x_agg.numpy()
    if view in ("LOCAL", "LOCAL_TIME"):
        x = bundle.x_local.numpy()
        if view == "LOCAL_TIME":
            x = np.concatenate([x, _time_column(bundle).numpy()], axis=1)
        return x, np.zeros((bundle.num_nodes, bundle.agg_dim), dtype=np.float32)
    if view == "AGG":
        return bundle.x_agg.numpy(), np.zeros((bundle.num_nodes, bundle.agg_dim), dtype=np.float32)
    raise ValueError(f"Unknown feature view: {view}")


def view_tensor(bundle: Bundle, view: str) -> torch.Tensor:
    if view in ("FULL", "FULL_TIME"):
        x = bundle.x_full
        return torch.cat([x, _time_column(bundle)], dim=1) if view == "FULL_TIME" else x
    if view in ("LOCAL", "LOCAL_TIME"):
        x = bundle.x_local
        return torch.cat([x, _time_column(bundle)], dim=1) if view == "LOCAL_TIME" else x
    if view == "AGG":
        return bundle.x_agg
    raise ValueError(f"Unknown feature view: {view}")

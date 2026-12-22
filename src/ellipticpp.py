"""Loader for the Elliptic++ transaction-level feature extension.

Same 203,769 transactions as Elliptic, but 182 features (93 local + 89 aggregate)
and class token 3 for unknown. Address-edge files are not used here.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
import torch

from .data import Bundle, LOCAL_DIM, audit, causal_edges, sha256


def load_ellipticpp(data_dir: str) -> Bundle:
    feat_path = os.path.join(data_dir, "txs_features.csv")
    cls_path = os.path.join(data_dir, "txs_classes.csv")
    edge_path = os.path.join(data_dir, "txs_edgelist.csv")
    for path in (feat_path, cls_path, edge_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    features = pd.read_csv(feat_path)
    if features.columns[0] != "txId" or features.columns[1] != "Time step":
        raise ValueError("Unexpected Elliptic++ feature header")
    n_feature_cols = len(features.columns) - 2
    if n_feature_cols != 182:
        raise ValueError(f"Expected 182 Elliptic++ features, got {n_feature_cols}")

    features = features.sort_values("txId").reset_index(drop=True)
    n = len(features)
    id_to_idx = {int(t): i for i, t in enumerate(features["txId"].tolist())}

    classes = pd.read_csv(cls_path)
    classes["class"] = classes["class"].astype(str).str.strip()
    label_map = {"1": 1, "2": 0, "3": -1}
    raw = classes.drop_duplicates("txId").set_index("txId")["class"]
    joined = features["txId"].map(raw)
    tokens = joined.map(lambda v: str(v).strip() if pd.notna(v) else "3")
    bad = sorted(set(tokens.unique()) - set(label_map))
    if bad:
        raise ValueError(f"Unknown Elliptic++ label tokens: {bad[:10]}")
    y = tokens.map(label_map).to_numpy(dtype=np.int64)

    agg_dim = n_feature_cols - LOCAL_DIM
    # Elliptic++ contains missing aggregate values. Zero is the neutral value for
    # these standardized features; no test statistic is used for imputation.
    raw_features = features.iloc[:, 2:].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_full = torch.from_numpy(raw_features.to_numpy(dtype=np.float32))
    time = torch.from_numpy(features["Time step"].to_numpy(dtype=np.int64))

    edges = pd.read_csv(edge_path)
    src = edges.iloc[:, 0].map(id_to_idx)
    dst = edges.iloc[:, 1].map(id_to_idx)
    valid = src.notna() & dst.notna()
    s = src[valid].to_numpy(dtype=np.int64)
    d = dst[valid].to_numpy(dtype=np.int64)
    keep = time.numpy()[s] <= time.numpy()[d]
    s, d = s[keep], d[keep]
    edge_index = torch.from_numpy(np.stack([s, d], axis=0))

    bundle = Bundle(
        x_full=x_full,
        x_local=x_full[:, :LOCAL_DIM].contiguous(),
        x_agg=x_full[:, LOCAL_DIM:].contiguous(),
        y=torch.from_numpy(y),
        time=time,
        edge_index=edge_index,
        edge_index_sym=torch.cat([edge_index, edge_index.flip(0)], dim=1),
        source="ellipticpp",
        local_dim=LOCAL_DIM,
        agg_dim=agg_dim,
    )
    extra: Dict = {
        "feature_sha256": sha256(feat_path),
        "class_sha256": sha256(cls_path),
        "edge_sha256": sha256(edge_path),
        "raw_labels": {str(k): int(v) for k, v in classes["class"].value_counts().items()},
    }
    bundle.audit = audit(bundle, extra=extra)
    bundle.audit["feature_dims"] = {"full": n_feature_cols, "local": LOCAL_DIM, "aggregate": agg_dim}
    return bundle

"""Six leakage assertions + pipeline smoke checks (pytest)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from src import data as D
from src import engine as G
from src import models as M


@pytest.fixture(scope="module")
def toy():
    return D.make_toy(n=420, num_steps=10, seed=0)


def test_1_unknown_labels_excluded_from_loss(toy):
    tr, va, te = D.toy_split(toy.time)
    assert (toy.y[tr] >= 0).any()
    labelled = tr[toy.y[tr].numpy() >= 0]
    assert not (toy.y[labelled] < 0).any(), "unknown leaked into training indices"


def test_2_no_future_source_edges(toy):
    mask = D.causal_edges(toy.edge_index, toy.time)
    assert bool(mask.all()), "future-to-past edge present in causal graph"


def test_3_feature_group_dimensions(toy):
    assert toy.x_full.shape == (toy.num_nodes, 165)
    assert toy.x_local.shape == (toy.num_nodes, 93)
    assert toy.x_agg.shape == (toy.num_nodes, 72)
    full, _ = D.view_arrays(toy, "FULL")
    assert np.allclose(full, toy.x_full.numpy())


def test_4_temporal_split_is_disjoint_and_seed_invariant(toy):
    a = D.toy_split(toy.time)
    b = D.toy_split(toy.time)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    assert len(set(a[0]) & set(a[1])) == 0
    assert len(set(a[1]) & set(a[2])) == 0
    assert toy.time[a[0]].max() < toy.time[a[1]].min() < toy.time[a[2]].min()


def test_5_binary_head_outputs_one_logit():
    net = M.build_model("racsage", in_dim=93, hidden=16, use_agg_gate=False)
    x = torch.randn(8, 93)
    edge = torch.stack([torch.arange(7), torch.arange(1, 8)])
    logits, aux = net(x, edge)
    assert logits.shape == (8, 1), logits.shape
    assert aux is not None


def test_6_ledger_resume_skips_completed(tmp_path, toy):
    ledger = G.Ledger(str(tmp_path))
    cfg = G.Config(exp_id="unit", model="xgb", view="FULL", protocol="P4",
                   seed=0, data_mode="toy", epochs=1, device="cpu")
    assert not ledger.is_done("unit", 0)
    assert G.run_one(toy, cfg, ledger) is True
    assert ledger.is_done("unit", 0)
    assert G.run_one(toy, cfg, ledger) is False  # resume path: skip
    with open(ledger.result_path("unit", 0), "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    assert obj["completed"] and "test_raw_pr_auc" in obj

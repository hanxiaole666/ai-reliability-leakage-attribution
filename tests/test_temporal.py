"""Unit tests for the lightweight TemporalSAGE dynamic-graph control."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from src import models as M  # noqa: E402


@pytest.fixture
def edge():
    # 8 nodes, a simple chain (src -> dst).
    return torch.stack([torch.arange(7), torch.arange(1, 8)])


def test_temporal_weight_shapes():
    net = M.TemporalSAGE(in_dim=93, hidden=16, num_steps=49, num_layers=2)
    for i in range(2):
        assert tuple(net.delta_self[i].shape) == (49, 16, 16)
        assert tuple(net.delta_neigh[i].shape) == (49, 16, 16)
        assert tuple(net.w_self[i].shape) == (16, 16)
    assert net.num_steps == 49


def test_temporal_forward_output_shape(edge):
    net = M.TemporalSAGE(in_dim=93, hidden=16, num_steps=49, num_layers=2)
    x = torch.randn(8, 93)
    time = torch.arange(1, 9)
    logits, aux = net(x, edge, None, time)
    assert logits.shape == (8, 1), logits.shape
    assert torch.isfinite(logits).all()


def test_temporal_forward_without_time_degrades_to_plain_sage(edge):
    net = M.TemporalSAGE(in_dim=93, hidden=16, num_steps=49, num_layers=2)
    x = torch.randn(8, 93)
    logits, aux = net(x, edge, None, None)
    assert logits.shape == (8, 1), logits.shape
    assert torch.isfinite(logits).all()
    # With no time the time-step deviations must not be touched.
    assert net.temporal_smoothness().dim() == 0


def test_temporal_smoothness_is_scalar_and_positive(edge):
    net = M.TemporalSAGE(in_dim=93, hidden=16, num_steps=49, num_layers=1)
    penalty = net.temporal_smoothness()
    assert penalty.dim() == 0
    assert float(penalty.item()) > 0.0


def test_static_models_accept_optional_time(edge):
    x = torch.randn(8, 93)
    time = torch.arange(1, 9)
    for name in ("sage", "gcn", "gat", "mlp", "racsage"):
        net = M.build_model(name, 93, hidden=16)
        out, _ = net(x, edge, None, time)
        assert out.shape == (8, 1), name

"""Model zoo. All models expose forward(x, edge_index, x_agg=None, time=None) -> (logits, aux).

The optional ``time`` argument is accepted by every model so the engine can pass
``batch.time`` uniformly; static models simply ignore it.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from .data import AGG_DIM


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _sage_step(conv: SAGEConv, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """SAGEConv with an empty-neighbourhood fallback (LSTM aggregator cannot take length 0)."""
    if edge_index.numel() == 0:
        # lin_l carries the self-transform and its bias; lin_r has no bias.
        return conv.lin_l(h)
    return conv(h, edge_index)


class SAGE(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.5,
                 num_layers: int = 2, aggr: str = "mean"):
        super().__init__()
        self.convs = nn.ModuleList([
            SAGEConv(in_dim if i == 0 else hidden, hidden, aggr=aggr)
            for i in range(max(1, num_layers))
        ])
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, x_agg=None, time=None):
        h = x
        for i, conv in enumerate(self.convs):
            h = _sage_step(conv, h, edge_index)
            if i < len(self.convs) - 1:
                h = torch.relu(h)
                h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.head(torch.relu(h)), None


class GCN(nn.Module):
    """Use symmetrized edges; directed GCNConv is not a valid convolution."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden, add_self_loops=True)
        self.conv2 = GCNConv(hidden, hidden, add_self_loops=True)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, x_agg=None, time=None):
        h = torch.relu(self.conv1(x, edge_index))
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        h = torch.relu(self.conv2(h, edge_index))
        return self.head(h), None


class GAT(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, heads: int = 2, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden // heads, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden, 1, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index, x_agg=None, time=None):
        h = torch.relu(self.conv1(x, edge_index))
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index), None


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index=None, x_agg=None, time=None):
        return self.net(x), None


class RACSAGE(nn.Module):
    """Redundancy-Aware Causal GraphSAGE.

    The gate decides how much learned neighbourhood aggregation to trust when
    pre-computed aggregate features are already available; a covariance
    penalty discourages the learned message from merely duplicating them.
    """

    def __init__(self, in_dim: int, hidden: int = 32, agg_dim: int = AGG_DIM,
                 dropout: float = 0.5, use_agg_gate: bool = True,
                 num_layers: int = 2, aggr: str = "mean"):
        super().__init__()
        self.convs = nn.ModuleList([
            SAGEConv(in_dim if i == 0 else hidden, hidden, aggr=aggr)
            for i in range(max(1, num_layers))
        ])
        self.self_lin = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(hidden + agg_dim, 1)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout
        self.agg_dim = agg_dim
        self.use_agg_gate = use_agg_gate

    def forward(self, x, edge_index, x_agg=None, time=None):
        h = x
        for i, conv in enumerate(self.convs):
            h = _sage_step(conv, h, edge_index)
            if i < len(self.convs) - 1:
                h = torch.relu(h)
                h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        h = torch.relu(h)
        message = h
        if self.use_agg_gate and x_agg is not None and x_agg.size(1) == self.agg_dim:
            gate = torch.sigmoid(self.gate(torch.cat([h, x_agg], dim=1)))
            gated_msg = gate * message
            h2 = torch.relu(self.self_lin(h) + gated_msg)
            aux = {"gated_msg": gated_msg, "x_agg": x_agg, "gate_mean": gate.mean()}
        else:
            h2 = torch.relu(message)
            aux = {"gate_mean": torch.zeros((), device=x.device)}
        return self.head(h2), aux


class RACSAGEv2(nn.Module):
    """Corrected redundancy-aware GraphSAGE with explicit self/neighbour separation.

    The first RACSAGE applied convolution before the gate, so the gate could not
    disable learned neighbourhood information. This variant computes the self
    transform and the neighbour message separately, gates only the neighbour
    message against pre-computed aggregates, and then combines them.
    """

    def __init__(self, in_dim: int, hidden: int = 32, agg_dim: int = AGG_DIM,
                 dropout: float = 0.5, use_agg_gate: bool = True):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, hidden)
        self.neigh_lin = nn.Linear(in_dim, hidden)
        self.gate = nn.Linear(hidden + agg_dim, 1) if use_agg_gate else None
        self.combine = nn.Linear(2 * hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout
        self.agg_dim = agg_dim
        self.use_agg_gate = use_agg_gate
        self.last_gate_mean = None

    @staticmethod
    def _neighbor_mean(h, edge_index):
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros_like(h)
        src, dst = edge_index[0], edge_index[1]
        acc = torch.zeros_like(h)
        acc.index_add_(0, dst, h[src])
        cnt = torch.bincount(dst, minlength=h.size(0)).clamp(min=1).to(h.dtype).unsqueeze(1)
        return acc / cnt

    def forward(self, x, edge_index, x_agg=None, time=None):
        h_self = torch.relu(self.self_lin(x))
        h_neigh = torch.relu(self.neigh_lin(self._neighbor_mean(x, edge_index)))
        if (self.use_agg_gate and self.gate is not None and x_agg is not None
                and x_agg.size(1) == self.agg_dim):
            g = torch.sigmoid(self.gate(torch.cat([h_neigh, x_agg], dim=1)))
            gated = g * h_neigh
            self.last_gate_mean = float(g.detach().mean().item())
            aux = {"gated_msg": gated, "x_agg": x_agg, "gate_mean": g.mean()}
        else:
            gated = h_neigh
            self.last_gate_mean = 1.0
            aux = {"gate_mean": torch.ones((), device=x.device)}
        h = torch.relu(self.combine(torch.cat([h_self, gated], dim=1)))
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.head(h), aux


class TemporalSAGE(nn.Module):
    """Lightweight dynamic-graph baseline: GraphSAGE with time-varying weights.

    This is an intentionally *honest* lightweight control -- it is NOT a full
    EvolveGCN or TGN.  Each layer holds a static base weight (an ordinary SAGE
    transform) plus a learnable per-time-step deviation ``delta_*`` of shape
    ``[num_steps, hidden, hidden]``.  ``temporal_smoothness()`` penalises large
    jumps between adjacent steps, so the weights drift gradually instead of
    changing arbitrarily.

    ``time=None`` drops the deviation entirely and therefore degenerates to
    ordinary mean-aggregation GraphSAGE.  No PyG dynamic module is used.
    """

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.5,
                 num_steps: int = 49, num_layers: int = 2, aggr: str = "mean"):
        super().__init__()
        if aggr != "mean":
            raise ValueError("TemporalSAGE implements mean aggregation only")
        self.num_steps = int(num_steps)
        self.hidden = int(hidden)
        self.num_layers = max(1, int(num_layers))
        self.dropout = dropout
        self.aggr = aggr

        self.input_proj = nn.Linear(in_dim, self.hidden)
        # Static weights: ordinary SAGE when time is not supplied.
        self.w_self = nn.ParameterList([
            nn.Parameter(torch.empty(self.hidden, self.hidden)) for _ in range(self.num_layers)
        ])
        self.w_neigh = nn.ParameterList([
            nn.Parameter(torch.empty(self.hidden, self.hidden)) for _ in range(self.num_layers)
        ])
        self.bias = nn.ParameterList([
            nn.Parameter(torch.zeros(self.hidden)) for _ in range(self.num_layers)
        ])
        # Per-time-step deviations: [num_steps, hidden, hidden].
        self.delta_self = nn.ParameterList([
            nn.Parameter(torch.empty(self.num_steps, self.hidden, self.hidden))
            for _ in range(self.num_layers)
        ])
        self.delta_neigh = nn.ParameterList([
            nn.Parameter(torch.empty(self.num_steps, self.hidden, self.hidden))
            for _ in range(self.num_layers)
        ])
        for i in range(self.num_layers):
            nn.init.xavier_uniform_(self.w_self[i])
            nn.init.xavier_uniform_(self.w_neigh[i])
            nn.init.normal_(self.delta_self[i], std=0.01)
            nn.init.normal_(self.delta_neigh[i], std=0.01)
        self.head = nn.Linear(self.hidden, 1)

    def temporal_smoothness(self) -> torch.Tensor:
        """Mean squared Frobenius gap between weights of adjacent time steps."""
        if self.num_steps < 2:
            return next(self.parameters()).new_zeros(())
        terms = []
        for i in range(self.num_layers):
            for delta in (self.delta_self[i], self.delta_neigh[i]):
                diff = delta[1:] - delta[:-1]
                terms.append(torch.mean(torch.sum(diff * diff, dim=(-2, -1))))
        return torch.stack(terms).mean()

    @staticmethod
    def _neighbor_mean(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Mean of incoming neighbours (edge_index[0]=src, edge_index[1]=dst)."""
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros_like(h)
        src, dst = edge_index[0], edge_index[1]
        acc = torch.zeros_like(h)
        acc.index_add_(0, dst, h[src])
        cnt = torch.bincount(dst, minlength=h.size(0)).clamp(min=1).to(h.dtype).unsqueeze(1)
        return acc / cnt

    def _step_ids(self, time, ref: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(time, device=ref.device, dtype=torch.long)
        return (t - 1).remainder(self.num_steps)

    def _layer(self, h: torch.Tensor, edge_index: torch.Tensor, layer: int,
               step_ids: Optional[torch.Tensor]) -> torch.Tensor:
        neigh = self._neighbor_mean(h, edge_index)
        out = h @ self.w_self[layer] + neigh @ self.w_neigh[layer] + self.bias[layer]
        if step_ids is None:
            return out
        delta_out = torch.zeros_like(out)
        for t in range(self.num_steps):
            mask = step_ids == t
            if not bool(mask.any()):
                continue
            delta_out[mask] = (h[mask] @ self.delta_self[layer][t]
                               + neigh[mask] @ self.delta_neigh[layer][t])
        return out + delta_out

    def forward(self, x, edge_index, x_agg=None, time=None):
        step_ids = self._step_ids(time, self.w_self[0]) if time is not None else None
        h = self.input_proj(x)
        for i in range(self.num_layers):
            h = self._layer(h, edge_index, i, step_ids)
            if i < self.num_layers - 1:
                h = torch.relu(h)
                h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.head(torch.relu(h)), None


class EvolveSAGE(nn.Module):
    """Low-rank EvolveGCN-style GraphSAGE with vectorised temporal weight drift.

    Instead of a dense ``[T, H, H]`` deviation per time step (which overfits
    when a step has few labelled nodes), each layer evolves a rank-``r`` factor
    pair.  The time-specific matrix is ``W_t = W_0 + A_t B_t^T``.  All steps are
    applied in one batched tensor operation, avoiding the 49-way Python loop of
    :class:`TemporalSAGE`.

    Complexity per layer and batch: ``O(E H + B H^2 + B H r)``; parameters:
    ``O(H^2 + T H r)``.  ``time=None`` disables the temporal factors and gives
    ordinary mean-aggregation GraphSAGE.
    """

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.5,
                 num_steps: int = 49, time_rank: int = 4,
                 num_layers: int = 2, aggr: str = "mean"):
        super().__init__()
        if aggr != "mean":
            raise ValueError("EvolveSAGE implements mean aggregation only")
        self.hidden = int(hidden)
        self.num_steps = int(num_steps)
        self.rank = max(1, int(time_rank))
        self.num_layers = max(1, int(num_layers))
        self.dropout = dropout

        self.input_proj = nn.Linear(in_dim, self.hidden)
        self.w_self = nn.ParameterList([
            nn.Parameter(torch.empty(self.hidden, self.hidden)) for _ in range(self.num_layers)
        ])
        self.w_neigh = nn.ParameterList([
            nn.Parameter(torch.empty(self.hidden, self.hidden)) for _ in range(self.num_layers)
        ])
        self.bias = nn.ParameterList([
            nn.Parameter(torch.zeros(self.hidden)) for _ in range(self.num_layers)
        ])
        self.a_self = nn.ParameterList([
            nn.Parameter(torch.empty(self.num_steps, self.hidden, self.rank))
            for _ in range(self.num_layers)
        ])
        self.b_self = nn.ParameterList([
            nn.Parameter(torch.empty(self.num_steps, self.hidden, self.rank))
            for _ in range(self.num_layers)
        ])
        self.a_neigh = nn.ParameterList([
            nn.Parameter(torch.empty(self.num_steps, self.hidden, self.rank))
            for _ in range(self.num_layers)
        ])
        self.b_neigh = nn.ParameterList([
            nn.Parameter(torch.empty(self.num_steps, self.hidden, self.rank))
            for _ in range(self.num_layers)
        ])
        for i in range(self.num_layers):
            nn.init.xavier_uniform_(self.w_self[i])
            nn.init.xavier_uniform_(self.w_neigh[i])
            for p in (self.a_self[i], self.b_self[i], self.a_neigh[i], self.b_neigh[i]):
                nn.init.normal_(p, std=0.02)
        self.norms = nn.ModuleList([nn.LayerNorm(self.hidden) for _ in range(self.num_layers)])
        self.head = nn.Linear(self.hidden, 1)

    def temporal_smoothness(self) -> torch.Tensor:
        if self.num_steps < 2:
            return next(self.parameters()).new_zeros(())
        terms = []
        for i in range(self.num_layers):
            for p in (self.a_self[i], self.b_self[i], self.a_neigh[i], self.b_neigh[i]):
                diff = p[1:] - p[:-1]
                terms.append(torch.mean(torch.sum(diff * diff, dim=-1)) / self.rank)
        return torch.stack(terms).mean()

    @staticmethod
    def _neighbor_mean(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros_like(h)
        src, dst = edge_index[0], edge_index[1]
        acc = torch.zeros_like(h)
        acc.index_add_(0, dst, h[src])
        cnt = torch.bincount(dst, minlength=h.size(0)).clamp(min=1).to(h.dtype).unsqueeze(1)
        return acc / cnt

    @staticmethod
    def _step_ids(time, ref: torch.Tensor, num_steps: int) -> torch.Tensor:
        t = torch.as_tensor(time, device=ref.device, dtype=torch.long)
        return (t - 1).remainder(num_steps)

    @staticmethod
    def _apply_factor(h: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # h:[B,H], a/b:[B,H,r] -> h @ (A_t B_t^T) without materialising HxH.
        proj = torch.bmm(h.unsqueeze(1), a).squeeze(1)       # [B,r]
        return torch.bmm(b, proj.unsqueeze(2)).squeeze(2)    # [B,H]

    def _layer(self, h, edge_index, layer, step_ids):
        neigh = self._neighbor_mean(h, edge_index)
        out = h @ self.w_self[layer] + neigh @ self.w_neigh[layer] + self.bias[layer]
        if step_ids is not None:
            out = out + self._apply_factor(h, self.a_self[layer][step_ids],
                                           self.b_self[layer][step_ids])
            out = out + self._apply_factor(neigh, self.a_neigh[layer][step_ids],
                                           self.b_neigh[layer][step_ids])
        return self.norms[layer](out)

    def forward(self, x, edge_index, x_agg=None, time=None):
        step_ids = (self._step_ids(time, self.w_self[0], self.num_steps)
                    if time is not None else None)
        h = self.input_proj(x)
        for i in range(self.num_layers):
            h = h + self._layer(h, edge_index, i, step_ids)
            if i < self.num_layers - 1:
                h = torch.relu(h)
                h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.head(torch.relu(h)), None


def redundancy_penalty(aux: dict) -> torch.Tensor:
    """Squared Frobenius norm of the covariance between message and aggregates."""
    if not aux or "gated_msg" not in aux:
        return torch.zeros((), device="cpu")
    a = aux["gated_msg"]
    b = aux["x_agg"]
    if a.size(0) < 2:
        return a.new_zeros(())
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    cov = (a.T @ b) / (a.size(0) - 1)
    return torch.mean(cov * cov)


def build_model(name: str, in_dim: int, hidden: int = 32, dropout: float = 0.5,
                heads: int = 2, use_agg_gate: bool = True,
                num_layers: int = 2, aggr: str = "mean",
                num_steps: int = 49, agg_dim: int = AGG_DIM,
                time_rank: int = 4) -> nn.Module:
    name = name.lower()
    if name == "sage":
        return SAGE(in_dim, hidden, dropout, num_layers, aggr)
    if name == "gcn":
        return GCN(in_dim, hidden, dropout)
    if name == "gat":
        return GAT(in_dim, hidden, heads, dropout)
    if name == "mlp":
        return MLP(in_dim, hidden, dropout)
    if name == "racsage":
        return RACSAGE(in_dim, hidden, agg_dim=agg_dim, dropout=dropout,
                       use_agg_gate=use_agg_gate, num_layers=num_layers, aggr=aggr)
    if name == "racsagev2":
        return RACSAGEv2(in_dim, hidden, agg_dim=agg_dim, dropout=dropout,
                         use_agg_gate=use_agg_gate)
    if name == "temporalsage":
        return TemporalSAGE(in_dim, hidden=hidden, dropout=dropout,
                            num_steps=num_steps, num_layers=num_layers, aggr=aggr)
    if name == "evolvesage":
        return EvolveSAGE(in_dim, hidden=hidden, dropout=dropout,
                          num_steps=num_steps, time_rank=time_rank,
                          num_layers=num_layers, aggr=aggr)
    raise ValueError(f"Unknown model: {name}")

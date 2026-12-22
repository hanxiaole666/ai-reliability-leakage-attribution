"""Experiment execution, append-only ledger, seed-level resume, and suites."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch.utils.data import DataLoader as TorchDataLoader

from . import data as D
from . import evaluate as E
from . import models as M

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Config:
    exp_id: str
    model: str
    view: str = "FULL"
    protocol: str = "P4"
    seed: int = 0
    epochs: int = 30
    patience: int = 5
    hidden: int = 32
    lr: float = 0.01
    weight_decay: float = 5e-4
    dropout: float = 0.5
    batch_size: int = 256
    num_neighbors: int = 10
    num_layers: int = 2
    aggr: str = "mean"
    num_steps: int = 49
    time_rank: int = 4
    lambda_temporal: float = 0.01
    full_batch: bool = False
    label_visibility: str = "train_only"
    heads: int = 2
    lambda_red: float = 0.05
    lambda_cons: float = 0.02
    perturb: str = "none"
    device: str = "cpu"
    data_mode: str = "toy"
    train_steps: int = 27
    valid_steps: int = 10
    test_steps: int = 12
    n_boot: int = 2000
    notes: str = ""


class Ledger:
    """Append-only run ledger. Never overwrite; skip only verified completed seeds."""

    def __init__(self, root: str):
        from pathlib import Path
        self.root = Path(root).resolve()
        os.makedirs(self.root, exist_ok=True)
        self.jsonl = os.path.join(root, "ledger.jsonl")
        self.log = os.path.join(root, "ledger.log")
        with open(self.log, "a", encoding="utf-8") as fh:
            fh.write(f"[{now()}] LEDGER_INIT root={root}\n")

    def note(self, msg: str) -> None:
        line = f"[{now()}] {msg}\n"
        with open(self.log, "a", encoding="utf-8") as fh:
            fh.write(line)
        print(line.rstrip(), flush=True)

    def record(self, event: str, **fields) -> None:
        obj = {"ts": now(), "event": event}
        obj.update(fields)
        with open(self.jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def result_path(self, exp_id: str, seed: int) -> str:
        return os.path.join(self.root, exp_id, f"seed_{seed}.json")

    def is_done(self, exp_id: str, seed: int) -> bool:
        path = self.result_path(exp_id, seed)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return False
        try:
            with open(path, "r", encoding="utf-8") as fh:
                obj = json.load(fh)
            return bool(obj.get("completed")) and "test_raw_pr_auc" in obj
        except (json.JSONDecodeError, OSError):
            return False

    def write_result(self, exp_id: str, seed: int, payload: Dict) -> str:
        folder = os.path.join(self.root, exp_id)
        os.makedirs(folder, exist_ok=True)
        final = self.result_path(exp_id, seed)
        tmp = final + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
        os.replace(tmp, final)  # atomic: interruption cannot leave a partial result
        self.record("result", exp_id=exp_id, seed=seed, path=final)
        return final

    def load_results(self, exp_id: str) -> List[Dict]:
        out = []
        folder = os.path.join(self.root, exp_id)
        if not os.path.isdir(folder):
            return out
        for name in sorted(os.listdir(folder)):
            if name.startswith("seed_") and name.endswith(".json"):
                try:
                    with open(os.path.join(folder, name), "r", encoding="utf-8") as fh:
                        obj = json.load(fh)
                    if obj.get("completed"):
                        out.append(obj)
                except (json.JSONDecodeError, OSError):
                    continue
        return out


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enable_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):  # pragma: no cover
        pass
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def resolve_split(bundle: D.Bundle, cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cfg.protocol == "P1":
        return D.random_split(bundle.num_nodes, cfg.seed)
    if cfg.protocol in ("P2b", "P6"):
        return D.temporal_block_random_split(
            bundle.time, cfg.seed, cfg.train_steps, cfg.valid_steps, cfg.test_steps)
    if cfg.protocol == "P2b_e38":
        tr, va, te = D.temporal_block_random_split(
            bundle.time, cfg.seed, cfg.train_steps, cfg.valid_steps, cfg.test_steps)
        steps = np.sort(np.unique(bundle.time.numpy()))
        late = np.flatnonzero(np.isin(bundle.time.numpy(), steps[37:37 + cfg.test_steps]))
        te = np.intersect1d(te, late)
        return tr, va, te
    if cfg.data_mode == "toy":
        return D.toy_split(bundle.time)
    return D.chronological_split(bundle.time, cfg.train_steps, cfg.valid_steps, cfg.test_steps)


def resolve_edges(bundle: D.Bundle, cfg: Config) -> torch.Tensor:
    if cfg.protocol in ("P1", "P2"):
        return bundle.edge_index_sym  # diagnostic: includes future -> past messages
    if cfg.protocol in ("P5", "P6"):
        # txId-order proxy: keep only edges whose source has a smaller txId.
        # Node indices follow canonical txId order, so src < dst is the proxy.
        idx = bundle.edge_index
        mask = idx[0] < idx[1]
        return idx[:, mask]
    return bundle.edge_index


def apply_perturbation(bundle: D.Bundle, split: Tuple[np.ndarray, np.ndarray, np.ndarray],
                       cfg: Config) -> Tuple[D.Bundle, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if cfg.perturb == "none":
        return bundle, split
    rng = np.random.default_rng(cfg.seed + 1000)
    y = bundle.y.clone()
    edges = resolve_edges(bundle, cfg).clone()
    tr, va, te = split
    if cfg.perturb in ("label_flip_5", "label_flip_10"):
        rate = 0.05 if cfg.perturb.endswith("5") else 0.10
        labelled = tr[y[tr].numpy() >= 0]
        flip = rng.choice(labelled, size=max(1, int(len(labelled) * rate)), replace=False)
        y[flip] = 1 - y[flip]
    elif cfg.perturb in ("balanced_label_flip_5", "balanced_label_flip_10"):
        # Flip equal numbers of positive and negative training labels so the
        # illicit prior is preserved exactly. This is the prior-neutral control.
        rate = 0.05 if cfg.perturb.endswith("5") else 0.10
        labelled = tr[y[tr].numpy() >= 0]
        n_total = max(2, int(len(labelled) * rate))
        pos = labelled[y[labelled].numpy() == 1]
        neg = labelled[y[labelled].numpy() == 0]
        n_each = min(len(pos), len(neg), max(1, n_total // 2))
        for pool in (pos, neg):
            if len(pool):
                flip = rng.choice(pool, size=n_each, replace=False)
                y[flip] = 1 - y[flip]
    elif cfg.perturb in ("edge_drop_10", "edge_drop_20"):
        rate = 0.10 if cfg.perturb.endswith("10") else 0.20
        keep = rng.random(edges.size(1)) >= rate
        edges = edges[:, keep]
    elif cfg.perturb == "time_roll":
        steps = np.sort(np.unique(bundle.time.numpy()))
        shift = max(1, len(steps) // 6)
        tr2 = np.flatnonzero(np.isin(bundle.time.numpy(), steps[:-shift]))
        va2 = np.flatnonzero(np.isin(bundle.time.numpy(), steps[-shift:-max(1, shift // 2)]))
        te2 = np.flatnonzero(np.isin(bundle.time.numpy(), steps[-max(1, shift // 2):]))
        split = (tr2, va2, te2)
    else:
        raise ValueError(f"Unknown perturbation {cfg.perturb}")
    perturbed = D.Bundle(
        x_full=bundle.x_full, x_local=bundle.x_local, x_agg=bundle.x_agg,
        y=y, time=bundle.time, edge_index=edges,
        edge_index_sym=torch.cat([edges, edges.flip(0)], dim=1),
        source=bundle.source + "+perturbed", audit=dict(bundle.audit),
    )
    return perturbed, split


class SubgraphBatch:
    """Minimal PyG-compatible batch, independent of pyg-lib / torch-sparse."""

    def __init__(self, n_id: np.ndarray, edge_index: np.ndarray, y: np.ndarray,
                 batch_size: int, time: Optional[np.ndarray] = None):
        self.n_id = torch.as_tensor(n_id, dtype=torch.long)
        self.edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.batch_size = int(batch_size)
        # Time is used only to index CPU-independent model parameters; keep it on CPU.
        if time is None:
            time = np.zeros(len(n_id), dtype=np.int64)
        self.time = torch.as_tensor(np.asarray(time), dtype=torch.long)

    def to(self, device):
        # n_id and time index CPU-resident data / model parameters; keep them on CPU.
        self.edge_index = self.edge_index.to(device)
        return self


class SimpleNeighborLoader:
    """Inductive k-hop incoming-neighbour sampler using CSR + numpy only.

    Avoids the optional pyg-lib/torch-sparse dependency of NeighborLoader while
    preserving the same contract: batch.n_id, batch.batch_size, batch.edge_index
    with LOCAL indices, and batch.y aligned to batch.n_id.
    """

    def __init__(self, graph: Data, input_nodes: np.ndarray, num_layers: int,
                 fanout: int, batch_size: int, shuffle: bool, generator_seed: int):
        from scipy.sparse import csr_matrix
        self.num_nodes = int(graph.x.size(0))
        src = graph.edge_index[0].numpy()
        dst = graph.edge_index[1].numpy()
        # row = target node, col = incoming source node
        self.adj = csr_matrix(
            (np.ones(len(src), dtype=np.int8), (dst, src)),
            shape=(self.num_nodes, self.num_nodes),
        )
        self.input_nodes = np.asarray(input_nodes, dtype=np.int64)
        self.num_layers = int(num_layers)
        self.fanout = int(fanout)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(generator_seed)
        self.y = graph.y.numpy() if hasattr(graph, "y") and graph.y is not None else np.zeros(self.num_nodes)
        self.time = (graph.time.numpy() if hasattr(graph, "time") and graph.time is not None
                     else np.zeros(self.num_nodes, dtype=np.int64))

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        order = self.input_nodes.copy()
        if self.shuffle:
            rng.shuffle(order)
        for start in range(0, len(order), self.batch_size):
            seeds = order[start:start + self.batch_size]
            yield self._make_batch(seeds, rng)

    def __len__(self) -> int:
        return int(np.ceil(len(self.input_nodes) / self.batch_size))

    def _make_batch(self, seeds: np.ndarray, rng) -> SubgraphBatch:
        local_of = np.full(self.num_nodes, -1, dtype=np.int64)
        global_ids: list[int] = []
        edge_rows: list[int] = []
        edge_cols: list[int] = []

        def add(node: int) -> int:
            if local_of[node] < 0:
                local_of[node] = len(global_ids)
                global_ids.append(int(node))
            return int(local_of[node])

        for node in seeds:
            add(int(node))
        current = list(seeds)

        for _ in range(self.num_layers):
            nxt: list[int] = []
            for target in current:
                lo = self.adj.indptr[target]
                hi = self.adj.indptr[target + 1]
                sources = self.adj.indices[lo:hi]
                if len(sources) == 0:
                    continue
                take = len(sources) if self.fanout <= 0 else min(self.fanout, len(sources))
                chosen = rng.choice(sources, size=take, replace=False) if take < len(sources) else sources
                dst_local = local_of[target]
                for src_node in chosen:
                    src_local = add(int(src_node))
                    edge_rows.append(src_local)
                    edge_cols.append(dst_local)
                    if int(src_node) not in nxt:
                        nxt.append(int(src_node))
            current = nxt
            if not current:
                break

        n_id = np.asarray(global_ids, dtype=np.int64)
        if edge_rows:
            rows = np.asarray(edge_rows, dtype=np.int64)
            cols = np.asarray(edge_cols, dtype=np.int64)
            # PyG's LSTM aggregator requires edge_index sorted by destination.
            order = np.argsort(cols, kind="stable")
            edges = np.stack([rows[order], cols[order]], axis=0)
        else:
            edges = np.empty((2, 0), dtype=np.int64)
        return SubgraphBatch(n_id, edges, self.y[n_id], len(seeds), self.time[n_id])


def _loader(graph: Data, idx: np.ndarray, cfg: Config, shuffle: bool,
            generator_seed: int) -> SimpleNeighborLoader:
    nn = [-1] * cfg.num_layers if cfg.num_neighbors <= 0 else [cfg.num_neighbors] * cfg.num_layers
    return SimpleNeighborLoader(
        graph, np.asarray(idx, dtype=np.int64), cfg.num_layers,
        nn[0] if nn[0] > 0 else 0, cfg.batch_size, shuffle, generator_seed,
    )


def _predict_gnn(model: nn.Module, loader: SimpleNeighborLoader, x: torch.Tensor,
                 agg: torch.Tensor, device: torch.device, need_agg: bool):
    model.eval()
    logits_list, y_list, ids = [], [], []
    with torch.no_grad():
        for batch in loader:
            seed_ids = batch.n_id[:batch.batch_size]
            xb = x[batch.n_id].to(device)          # ALL sampled nodes, not just seeds
            ab = agg[batch.n_id].to(device) if need_agg else None
            out, _ = model(xb, batch.edge_index.to(device), ab, batch.time)
            logits_list.append(out[:batch.batch_size].cpu().numpy().ravel())
            y_list.append(batch.y[:batch.batch_size].numpy().ravel())
            ids.append(seed_ids.numpy())
    if not logits_list:
        return np.array([]), np.array([]), np.array([], dtype=np.int64)
    return np.concatenate(logits_list), np.concatenate(y_list), np.concatenate(ids)


def _predict_gnn_no_edges(model: nn.Module, loader: SimpleNeighborLoader, x: torch.Tensor,
                          agg: torch.Tensor, device: torch.device, need_agg: bool):
    """Same seed nodes, but all incoming edges removed (structural counterfactual)."""
    model.eval()
    logits = []
    empty = torch.empty((2, 0), dtype=torch.long, device=device)
    with torch.no_grad():
        for batch in loader:
            seed_ids = batch.n_id[:batch.batch_size]
            xb = x[seed_ids].to(device)
            ab = agg[seed_ids].to(device) if need_agg else None
            out, _ = model(xb, empty, ab, batch.time[:batch.batch_size])
            logits.append(out[:batch.batch_size].cpu().numpy().ravel())
    return np.concatenate(logits) if logits else np.array([])


def train_gnn(bundle: D.Bundle, split, cfg: Config) -> Dict:
    set_all_seeds(cfg.seed)
    bundle, split = apply_perturbation(bundle, split, cfg)
    tr, va, te = split
    labelled_tr = tr[bundle.y[tr].numpy() >= 0]
    labelled_va = va[bundle.y[va].numpy() >= 0]
    labelled_te = te[bundle.y[te].numpy() >= 0]
    if len(labelled_tr) == 0 or len(labelled_te) == 0:
        raise RuntimeError("A temporal partition has no labelled nodes")

    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device != "cpu" else "cpu")
    x = D.view_tensor(bundle, cfg.view)
    need_agg = cfg.model in ("racsage", "racsagev2") and cfg.view.startswith("FULL")
    agg = bundle.x_agg if need_agg else torch.zeros((bundle.num_nodes, D.AGG_DIM))
    edges = bundle.edge_index_sym if cfg.model == "gcn" else resolve_edges(bundle, cfg)
    graph = Data(x=x, edge_index=edges, y=bundle.y, time=bundle.time)
    train_loader = _loader(graph, labelled_tr, cfg, True, cfg.seed)
    valid_loader = _loader(graph, labelled_va, cfg, False, cfg.seed + 1)
    test_loader = _loader(graph, labelled_te, cfg, False, cfg.seed + 2)

    in_dim = x.size(1)
    model = M.build_model(cfg.model, in_dim, cfg.hidden, cfg.dropout, cfg.heads,
                          use_agg_gate=(cfg.model in ("racsage", "racsagev2") and cfg.view.startswith("FULL")),
                          num_layers=cfg.num_layers, aggr=cfg.aggr,
                          num_steps=cfg.num_steps, time_rank=cfg.time_rank,
                          agg_dim=bundle.agg_dim).to(device)
    has_temporal = cfg.lambda_temporal > 0 and hasattr(model, "temporal_smoothness")
    pos = int((bundle.y[labelled_tr] == 1).sum())
    neg = int((bundle.y[labelled_tr] == 0).sum())
    weight = torch.tensor([neg / max(1, pos)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)

    best, best_state, stale, history = -np.inf, None, 0, []
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    if cfg.full_batch:
        x_dev = x.to(device)
        agg_dev = agg.to(device) if need_agg else None
        edges_dev = edges.to(device)
        time_dev = bundle.time  # stays on CPU; TemporalSAGE maps indices internally
        tr_t = torch.as_tensor(labelled_tr, dtype=torch.long, device=device)
        va_t = torch.as_tensor(labelled_va, dtype=torch.long, device=device)
        te_t = torch.as_tensor(labelled_te, dtype=torch.long, device=device)
        ytr = bundle.y[labelled_tr].to(device).float().unsqueeze(1)
        empty_dev = torch.empty((2, 0), dtype=torch.long, device=device)
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            optim.zero_grad(set_to_none=True)
            logits, aux = model(x_dev, edges_dev, agg_dev, time_dev)
            loss = criterion(logits[tr_t], ytr)
            if cfg.model in ("racsage", "racsagev2") and cfg.lambda_red > 0 and aux and "gated_msg" in aux:
                loss = loss + cfg.lambda_red * M.redundancy_penalty(aux)
            if has_temporal:
                loss = loss + cfg.lambda_temporal * model.temporal_smoothness()
            if cfg.lambda_cons > 0:
                logits2, _ = model(x_dev, empty_dev, agg_dev, time_dev)
                p1 = torch.sigmoid(logits[tr_t].squeeze(-1))
                p2 = torch.sigmoid(logits2[tr_t].squeeze(-1))
                pm = 0.5 * (p1 + p2)
                eps = 1e-6
                kl1 = (p1 * (torch.log(p1 + eps) - torch.log(pm + eps))).mean()
                kl2 = (p2 * (torch.log(p2 + eps) - torch.log(pm + eps))).mean()
                loss = loss + cfg.lambda_cons * (kl1 + kl2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            running = float(loss.item())
            vl = logits[va_t].detach().cpu().numpy().ravel()
            vm = E.metrics(bundle.y[labelled_va].numpy(),
                           torch.sigmoid(torch.as_tensor(vl)).numpy())
            history.append({"epoch": epoch, "loss": running, "valid_pr_auc": vm["pr_auc"]})
            score = vm["pr_auc"]
            score = -np.inf if np.isnan(score) else score
            if score > best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= cfg.patience:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            logits, _ = model(x_dev, edges_dev, agg_dev, time_dev)
            tl = logits[te_t].cpu().numpy().ravel()
            vl = logits[va_t].cpu().numpy().ravel()
            cf_logits, _ = model(x_dev, empty_dev, agg_dev, time_dev)
            tlc = cf_logits[te_t].cpu().numpy().ravel()
        test_prob = 1.0 / (1.0 + np.exp(-np.clip(tl, -30, 30)))
        val_prob = 1.0 / (1.0 + np.exp(-np.clip(vl, -30, 30)))
        cf_prob = 1.0 / (1.0 + np.exp(-np.clip(tlc, -30, 30)))
        edge_delta = float(np.mean(np.abs(test_prob - cf_prob)))
        peak_vram = float(torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0
        return {
            "val_logits": vl, "val_y": bundle.y[labelled_va].numpy(),
            "test_logits": tl, "test_y": bundle.y[labelled_te].numpy(),
            "test_time": bundle.time[labelled_te].numpy().copy(),
            "val_prob": val_prob, "test_prob": test_prob,
            "metrics": E.metrics(bundle.y[labelled_te].numpy(), test_prob),
            "edge_counterfactual_delta": edge_delta,
            "peak_vram_mb": peak_vram,
            "parameters": M.count_parameters(model),
            "epochs_trained": len(history), "best_valid_pr_auc": float(best),
            "seconds": time.time() - t0, "history": history,
            "device_used": str(device),
        }

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            seed_ids = batch.n_id[:batch.batch_size]
            yb = bundle.y[seed_ids].to(device).float().unsqueeze(1)
            xb = x[batch.n_id].to(device)          # ALL sampled nodes (n_id), required by PyG conv
            ab = agg[batch.n_id].to(device) if need_agg else None
            optim.zero_grad(set_to_none=True)
            logits, aux = model(xb, batch.edge_index, ab, batch.time)
            loss = criterion(logits[:batch.batch_size], yb)
            if cfg.model in ("racsage", "racsagev2") and cfg.lambda_red > 0 and aux and "gated_msg" in aux:
                loss = loss + cfg.lambda_red * M.redundancy_penalty(aux)
            if has_temporal:
                loss = loss + cfg.lambda_temporal * model.temporal_smoothness()
            if cfg.lambda_cons > 0:
                mask = torch.rand(batch.edge_index.size(1), device=device) > 0.2
                logits2, _ = model(xb, batch.edge_index[:, mask], ab, batch.time)
                p1 = torch.sigmoid(logits[:batch.batch_size].squeeze(-1))
                p2 = torch.sigmoid(logits2[:batch.batch_size].squeeze(-1))
                pm = 0.5 * (p1 + p2)
                eps = 1e-6
                kl1 = (p1 * (torch.log(p1 + eps) - torch.log(pm + eps))).mean()
                kl2 = (p2 * (torch.log(p2 + eps) - torch.log(pm + eps))).mean()
                loss = loss + cfg.lambda_cons * (kl1 + kl2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            running += float(loss.item())
        vl, vy, _ = _predict_gnn(model, valid_loader, x, agg, device, need_agg)
        vm = E.metrics(vy, torch.sigmoid(torch.as_tensor(vl)).numpy()) if len(vl) else {"pr_auc": float("nan")}
        history.append({"epoch": epoch, "loss": running, "valid_pr_auc": vm["pr_auc"]})
        score = vm["pr_auc"]
        score = -np.inf if np.isnan(score) else score
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    tl, ty, _ = _predict_gnn(model, test_loader, x, agg, device, need_agg)
    vl, vy, _ = _predict_gnn(model, valid_loader, x, agg, device, need_agg)
    test_prob = 1.0 / (1.0 + np.exp(-np.clip(tl, -30, 30)))
    val_prob = 1.0 / (1.0 + np.exp(-np.clip(vl, -30, 30)))
    tl_cf = _predict_gnn_no_edges(model, test_loader, x, agg, device, need_agg)
    if len(tl_cf) == len(tl):
        cf_prob = 1.0 / (1.0 + np.exp(-np.clip(tl_cf, -30, 30)))
        edge_delta = float(np.mean(np.abs(test_prob - cf_prob)))
    else:
        edge_delta = float("nan")
    peak_vram = float(torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0
    return {
        "val_logits": vl, "val_y": vy, "test_logits": tl, "test_y": ty,
        "test_time": bundle.time[labelled_te].numpy().copy(),
        "val_prob": val_prob, "test_prob": test_prob,
        "metrics": E.metrics(ty, test_prob),
        "edge_counterfactual_delta": edge_delta,
        "gate_mean": float(getattr(model, "last_gate_mean", 1.0)),
        "peak_vram_mb": peak_vram,
        "parameters": M.count_parameters(model),
        "epochs_trained": len(history), "best_valid_pr_auc": float(best),
        "seconds": time.time() - t0, "history": history,
        "device_used": str(device),
    }


def _sklearn_model(name: str, cfg: Config, pos: int, neg: int):
    if name == "lr":
        return LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=1)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, max_depth=10, n_jobs=4,
                                      class_weight="balanced", random_state=cfg.seed)
    if name == "extratrees":
        return ExtraTreesClassifier(n_estimators=300, max_depth=12, n_jobs=4,
                                    class_weight="balanced", random_state=cfg.seed)
    if name == "xgb":
        if XGBClassifier is None:
            raise RuntimeError("xgboost not installed")
        return XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                             n_jobs=4, eval_metric="aucpr", scale_pos_weight=neg / max(1, pos),
                             random_state=cfg.seed)
    if name == "lgbm":
        if LGBMClassifier is None:
            raise RuntimeError("lightgbm not installed")
        return LGBMClassifier(n_estimators=250, num_leaves=31, learning_rate=0.05,
                              n_jobs=4, class_weight="balanced", random_state=cfg.seed, verbose=-1)
    if name == "graphstats":
        return ExtraTreesClassifier(n_estimators=300, max_depth=12, n_jobs=4,
                                    class_weight="balanced", random_state=cfg.seed)
    raise ValueError(f"Unknown tabular model {name}")


def graph_stats_features(bundle: D.Bundle, x: np.ndarray, train_idx: np.ndarray,
                          y: np.ndarray, label_visibility: str = "train_only") -> np.ndarray:
    """Add in/out degree and an incoming-neighbour label prior.

    ``train_only`` is the deployable setting. ``test_leak`` is an intentional
    transductive ablation in which labelled test neighbours are visible.
    Unknown labels are never used in either case.
    """
    src = bundle.edge_index[0].numpy()
    dst = bundle.edge_index[1].numpy()
    n = bundle.num_nodes
    deg_in = np.bincount(dst, minlength=n).astype(np.float32)
    deg_out = np.bincount(src, minlength=n).astype(np.float32)
    train_label = np.full(n, -1.0, dtype=np.float64)
    if label_visibility == "train_only":
        train_label[train_idx] = y[train_idx]
    elif label_visibility == "test_leak":
        visible = y >= 0
        train_label[visible] = y[visible]
    else:
        raise ValueError(f"Unknown label visibility {label_visibility}")
    mask = train_label[src] >= 0
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    np.add.at(num, dst[mask], train_label[src[mask]])
    np.add.at(den, dst[mask], 1.0)
    prior = np.full(n, 0.5, dtype=np.float32)
    valid = den > 0
    prior[valid] = (num[valid] / den[valid]).astype(np.float32)
    return np.concatenate([x, deg_in[:, None], deg_out[:, None], prior[:, None]], axis=1)


def train_baseline(bundle: D.Bundle, split, cfg: Config) -> Dict:
    set_all_seeds(cfg.seed)
    bundle, split = apply_perturbation(bundle, split, cfg)
    tr, va, te = split
    x, _ = D.view_arrays(bundle, cfg.view)
    y = bundle.y.numpy()
    if cfg.model == "graphstats":
        x = graph_stats_features(bundle, x, tr, y, cfg.label_visibility)
    labelled_tr = tr[y[tr] >= 0]
    labelled_va = va[y[va] >= 0]
    labelled_te = te[y[te] >= 0]
    pos = int((y[labelled_tr] == 1).sum())
    neg = int((y[labelled_tr] == 0).sum())
    model = _sklearn_model(cfg.model, cfg, pos, neg)
    t0 = time.time()
    if cfg.model == "lr":
        scaler = StandardScaler().fit(x[labelled_tr])
        xtr = scaler.transform(x[labelled_tr])
        xva = scaler.transform(x[labelled_va])
        xte = scaler.transform(x[labelled_te])
    else:
        xtr, xva, xte = x[labelled_tr], x[labelled_va], x[labelled_te]
    model.fit(xtr, y[labelled_tr])
    if cfg.model == "lr":
        vl = model.decision_function(xva)
        tl = model.decision_function(xte)
        val_prob = 1.0 / (1.0 + np.exp(-np.clip(vl, -30, 30)))
        test_prob = 1.0 / (1.0 + np.exp(-np.clip(tl, -30, 30)))
    else:
        val_prob = np.clip(model.predict_proba(xva)[:, 1], 1e-6, 1 - 1e-6)
        test_prob = np.clip(model.predict_proba(xte)[:, 1], 1e-6, 1 - 1e-6)
        vl = np.log(val_prob / (1 - val_prob))
        tl = np.log(test_prob / (1 - test_prob))
    vy, ty = y[labelled_va], y[labelled_te]
    return {
        "val_logits": np.asarray(vl), "val_y": vy,
        "test_logits": np.asarray(tl), "test_y": ty,
        "test_time": bundle.time[labelled_te].numpy().copy(),
        "val_prob": val_prob, "test_prob": test_prob,
        "metrics": E.metrics(ty, test_prob),
        "edge_counterfactual_delta": float("nan"),
        "peak_vram_mb": 0.0,
        "parameters": int(getattr(model, "n_estimators", 0)) or 0,
        "epochs_trained": 0, "best_valid_pr_auc": float("nan"),
        "seconds": time.time() - t0, "history": [],
        "device_used": "cpu",
    }


GNN_MODELS = {"sage", "gcn", "gat", "racsage", "racsagev2", "mlp", "temporalsage", "evolvesage"}


def run_one(bundle: D.Bundle, cfg: Config, ledger: Ledger, force: bool = False) -> bool:
    if ledger.is_done(cfg.exp_id, cfg.seed) and not force:
        ledger.note(f"SKIP completed {cfg.exp_id}/seed_{cfg.seed}")
        return False
    ledger.note(f"START {cfg.exp_id}/seed_{cfg.seed} model={cfg.model} view={cfg.view} protocol={cfg.protocol}")
    ledger.record("start", exp_id=cfg.exp_id, seed=cfg.seed, config=asdict(cfg))
    try:
        split = resolve_split(bundle, cfg)
        fn = train_gnn if cfg.model in GNN_MODELS else train_baseline
        result = fn(bundle, split, cfg)
        clean = {}
        for key, value in result.items():
            if key == "history":
                continue
            if isinstance(value, np.ndarray):
                clean[key] = value.tolist()
            else:
                clean[key] = value
        payload = {
            "completed": True,
            "finished_at": now(),
            "config": asdict(cfg),
            "audit": bundle.audit,
            **clean,
            "history": result["history"][:5],
            "test_raw_pr_auc": result["metrics"]["pr_auc"],
        }
        ledger.write_result(cfg.exp_id, cfg.seed, payload)
        ledger.note(f"DONE  {cfg.exp_id}/seed_{cfg.seed} PR-AUC={result['metrics']['pr_auc']:.4f} "
                    f"secs={result['seconds']:.1f}")
        return True
    except KeyboardInterrupt:
        ledger.note(f"INTERRUPTED {cfg.exp_id}/seed_{cfg.seed} (result NOT written; resume will rerun this seed)")
        raise
    except Exception as exc:  # keep the suite alive but record the failure
        ledger.note(f"ERROR {cfg.exp_id}/seed_{cfg.seed}: {type(exc).__name__}: {exc}")
        ledger.record("error", exp_id=cfg.exp_id, seed=cfg.seed,
                      error_type=type(exc).__name__, error=str(exc))
        payload = {"completed": False, "finished_at": now(), "config": asdict(cfg),
                   "error": f"{type(exc).__name__}: {exc}"}
        ledger.write_result(cfg.exp_id, cfg.seed, payload)
        return False


def summarize(ledger: Ledger, exp_ids: List[str]) -> str:
    if not exp_ids:
        exp_ids = sorted(
            p.name for p in ledger.root.iterdir()
            if p.is_dir() and any(f.startswith("seed_") for f in os.listdir(p))
        )
    rows = []
    for exp_id in exp_ids:
        for obj in ledger.load_results(exp_id):
            cfg = obj.get("config", {})
            rows.append({
                "exp_id": exp_id,
                "seed": cfg.get("seed"),
                "model": cfg.get("model"),
                "view": cfg.get("view"),
                "protocol": cfg.get("protocol"),
                "perturb": cfg.get("perturb"),
                "pr_auc": obj.get("metrics", {}).get("pr_auc"),
                "roc_auc": obj.get("metrics", {}).get("roc_auc"),
                "f1": obj.get("metrics", {}).get("f1"),
                "recall": obj.get("metrics", {}).get("recall"),
                "recall_at_precision_0.9": obj.get("metrics", {}).get("recall_at_precision_0.9"),
                "precision_at_50": obj.get("metrics", {}).get("precision_at_50"),
                "precision_at_100": obj.get("metrics", {}).get("precision_at_100"),
                "precision_at_500": obj.get("metrics", {}).get("precision_at_500"),
                "brier": obj.get("metrics", {}).get("brier"),
                "ece": obj.get("metrics", {}).get("ece"),
                "edge_counterfactual_delta": obj.get("edge_counterfactual_delta"),
                "gate_mean": obj.get("gate_mean"),
                "peak_vram_mb": obj.get("peak_vram_mb"),
                "seconds": obj.get("seconds"),
                "completed": obj.get("completed"),
            })
    if not rows:
        return ""
    import pandas as pd
    frame = pd.DataFrame(rows)
    path = os.path.join(ledger.root, "summary.csv")
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def build_specs(suite: str, data_mode: str, seeds: List[int], smoke: bool) -> List[Config]:
    specs: List[Config] = []
    epochs = 3 if smoke else 30
    patience = 2 if smoke else 5
    base = dict(epochs=epochs, patience=patience, data_mode=data_mode)

    def add(exp_id: str, model: str, **kw):
        for seed in seeds:
            cfg = Config(exp_id=exp_id, model=model, seed=seed, **base)
            for k, v in kw.items():
                setattr(cfg, k, v)
            specs.append(cfg)

    if suite == "smoke":
        for proto in ("P1", "P2", "P3", "P4"):
            for m in ("sage", "xgb"):
                add(f"smoke_{proto}_{m}", m, protocol=proto,
                    view="LOCAL" if (proto == "P4" and m == "sage") else "FULL")
        for m in ("gcn", "gat", "mlp", "racsage"):
            add(f"smoke_model_{m}", m, view="LOCAL" if m in ("gcn", "gat", "mlp") else "FULL", protocol="P4")
        return specs

    if suite == "E1":
        for proto in ("P1", "P2", "P3", "P4"):
            for m in ("sage", "xgb"):
                add(f"E1_{proto}_{m}", m, protocol=proto,
                    view="LOCAL" if proto == "P4" else "FULL")
        return specs

    if suite == "E2":
        for m in ("lr", "rf", "extratrees", "xgb", "lgbm", "sage", "gcn", "gat", "mlp", "racsage"):
            add(f"E2_{m}", m, protocol="P4", view="LOCAL" if m in GNN_MODELS else "FULL")
        return specs

    if suite == "E3":
        for view in ("FULL", "LOCAL", "AGG"):
            for m in ("mlp", "sage", "racsage", "xgb"):
                add(f"E3_{view}_{m}", m, view=view, protocol="P4")
        return specs

    if suite == "E4":
        for pert in ("label_flip_5", "label_flip_10", "edge_drop_10", "edge_drop_20", "time_roll"):
            for m in ("xgb", "sage", "racsage"):
                add(f"E4_{pert}_{m}", m, view="LOCAL" if m in GNN_MODELS else "FULL",
                    protocol="P4", perturb=pert)
        return specs

    if suite == "E5":
        for m in ("xgb", "sage", "racsage"):
            add(f"E5_{m}", m, view="LOCAL" if m in GNN_MODELS else "FULL", protocol="P4")
        return specs

    if suite == "E7":
        for nb in (5, 10, 20, -1):
            for layers in (1, 2, 3):
                add(f"E7_nb{nb}_L{layers}", "sage", view="LOCAL", protocol="P4",
                    num_neighbors=nb, num_layers=layers)
        for hidden in (16, 32, 64, 128):
            add(f"E7_h{hidden}", "sage", view="LOCAL", protocol="P4", hidden=hidden)
        for aggr in ("mean", "max", "lstm"):
            add(f"E7_aggr_{aggr}", "sage", view="LOCAL", protocol="P4", aggr=aggr)
            add(f"E7_rac_aggr_{aggr}", "racsage", view="FULL", protocol="P4", aggr=aggr)
        return specs

    if suite == "E8":
        for m in ("xgb", "sage", "racsage"):
            add(f"E8_{m}", m, view="LOCAL" if m in GNN_MODELS else "FULL", protocol="P4")
        return specs

    if suite in ("E6", "E9"):
        return specs  # analysis-only suites

    if suite == "E10":
        for m in ("xgb", "sage", "racsage"):
            for tag in ("A", "B"):
                add(f"E10_rep{tag}_{m}", m, view="LOCAL" if m in GNN_MODELS else "FULL", protocol="P4")
        return specs

    if suite == "E11":
        for m in ("graphstats", "extratrees", "xgb"):
            add(f"E11_{m}", m, view="FULL", protocol="P4")
        return specs

    if suite == "E12":
        for view in ("LOCAL_TIME", "FULL_TIME"):
            for m in ("sage", "racsage"):
                add(f"E12_{view}_{m}", m, view=view, protocol="P4")
        for m in ("xgb", "sage", "racsage"):
            add(f"E12_roll_{m}", m, view="LOCAL" if m in GNN_MODELS else "FULL",
                protocol="P4", perturb="time_roll")
        return specs

    if suite in ("E13", "E13_static"):
        # Honest lightweight dynamic-graph control: NOT EvolveGCN / TGN.
        if suite == "E13":
            for view in ("LOCAL", "FULL"):
                add(f"E13_{view}_temporalsage", "temporalsage", view=view, protocol="P4")
        # Static SAGE control on the same views / protocol / command-line seeds.
        for view in ("LOCAL", "FULL"):
            add(f"E13_static_{view}_sage", "sage", view=view, protocol="P4")
        return specs

    if suite == "E14":
        for m in ("xgb", "sage", "racsage", "mlp"):
            add(f"E14_{m}", m, view="LOCAL" if m in GNN_MODELS else "FULL", protocol="P4")
        for m in ("xgb", "sage", "racsage", "mlp"):
            add(f"E14_full_{m}", m, view="FULL", protocol="P4")
        return specs

    if suite == "E15":
        for m in ("evolvesage", "temporalsage", "sage"):
            for view in ("LOCAL", "FULL"):
                add(f"E15_{view.lower()}_{m}", m, view=view, protocol="P4")
        return specs

    if suite == "E16":
        add("E16_sage_LOCAL", "sage", view="LOCAL", protocol="P4")
        add("E16_sage_FULL", "sage", view="FULL", protocol="P4")
        add("E16_racsagev2_LOCAL", "racsagev2", view="LOCAL", protocol="P4")
        add("E16_racsagev2_FULL_l0", "racsagev2", view="FULL", protocol="P4", lambda_red=0.0)
        add("E16_racsagev2_FULL_l05", "racsagev2", view="FULL", protocol="P4", lambda_red=0.05)
        add("E16_racsagev2_FULL_l2", "racsagev2", view="FULL", protocol="P4", lambda_red=0.2)
        return specs

    if suite == "E17":
        for proto in ("P1", "P2b", "P4"):
            for m in ("sage", "xgb"):
                add(f"E17_{proto}_{m}", m, view="LOCAL" if m == "sage" else "FULL", protocol=proto)
        return specs

    if suite == "E18":
        for vis in ("train_only", "test_leak"):
            add(f"E18_{vis}_graphstats", "graphstats", view="LOCAL", protocol="P4",
                label_visibility=vis)
        return specs

    if suite == "E19":
        for proto in ("P4", "P5"):
            for m in ("sage", "xgb"):
                add(f"E19_{proto}_{m}", m, view="LOCAL" if m == "sage" else "FULL", protocol=proto)
        return specs

    if suite == "E21":
        for m in ("lr", "rf", "extratrees", "xgb", "lgbm"):
            add(f"E21_{m}", m, view="LOCAL", protocol="P4")
        return specs

    if suite == "E22":
        add("E22_P1_sage", "sage", view="LOCAL", protocol="P1")
        add("E22_P2b_sage", "sage", view="LOCAL", protocol="P2b")
        add("E22_P4_sage", "sage", view="LOCAL", protocol="P4")
        return specs

    if suite == "E31":
        add("E31_P2_gcn", "gcn", view="FULL", protocol="P2")
        return specs

    if suite == "E32":
        add("E32_P4_local_xgb", "xgb", view="LOCAL", protocol="P4")
        add("E32_P2b_local_xgb", "xgb", view="LOCAL", protocol="P2b")
        add("E32_P4_local_sage", "sage", view="LOCAL", protocol="P4")
        add("E32_P2b_local_sage", "sage", view="LOCAL", protocol="P2b")
        return specs

    if suite == "E33":
        add("E33_P2b_full_sage", "sage", view="FULL", protocol="P2b")
        add("E33_P2b_full_xgb", "xgb", view="FULL", protocol="P2b")
        return specs

    if suite == "E34":
        add("E34_P2b_e38_sage", "sage", view="FULL", protocol="P2b_e38")
        add("E34_P2b_e38_xgb", "xgb", view="FULL", protocol="P2b_e38")
        return specs

    if suite == "E26":
        add("E26_P1_gcn", "gcn", view="FULL", protocol="P1")
        add("E26_P4_gcn", "gcn", view="LOCAL", protocol="P4")
        add("E26_P1_xgb", "xgb", view="FULL", protocol="P1")
        add("E26_P4_xgb", "xgb", view="LOCAL", protocol="P4")
        return specs

    if suite == "E27":
        for proto in ("P1", "P2", "P3", "P4", "P2b", "P5"):
            for m in ("sage", "xgb"):
                view = "FULL" if proto in ("P1", "P2", "P3") else "LOCAL"
                add(f"E27_{proto}_{m}", m, view=view, protocol=proto)
        return specs

    if suite == "E25":
        for pert in ("balanced_label_flip_5", "balanced_label_flip_10"):
            for m in ("xgb", "sage"):
                add(f"E25_{pert}_{m}", m, view="LOCAL" if m in GNN_MODELS else "FULL",
                    protocol="P4", perturb=pert)
        return specs

    if suite == "E24":
        add("E24_P2b_sage", "sage", view="LOCAL", protocol="P2b")
        add("E24_P4_sage", "sage", view="LOCAL", protocol="P4")
        return specs

    if suite == "E23":
        add("E23_local_sage", "sage", view="LOCAL", protocol="P4")
        add("E23_full_sage", "sage", view="FULL", protocol="P4")
        add("E23_full_mlp", "mlp", view="FULL", protocol="P4")
        return specs

    if suite == "E20":
        for proto in ("P2b", "P6", "P4", "P5"):
            add(f"E20_{proto}_sage", "sage", view="LOCAL", protocol=proto)
        return specs

    raise ValueError(f"Unknown suite {suite}")

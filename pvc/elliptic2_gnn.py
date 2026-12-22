# -*- coding: utf-8 -*-
"""E40: Elliptic2 neural replication of the evaluation-protocol effect.

Each labelled connected component is a small transaction graph (address nodes,
tx edges). A 2-layer GraphSAGE with mean readout performs component-level
classification. We compare the same protocol ladder as the main paper:

  P1 random / sym       -- co-located split, symmetric edges, FULL view
  P2 chrono / sym       -- chronological split, symmetric edges, FULL view
  P3 chrono / incoming  -- chronological split, incoming-only edges, FULL view
  P4 chrono / incoming  -- chronological split, incoming-only edges, LOCAL view

FULL view = 4 structural node stats + 130-d pooled subgraph embedding (shared
within a component); LOCAL view = 4 structural stats only, no pooled features.
This isolates split co-location, edge direction and aggregate-feature effects
on a SECOND real graph with genuine topology, which is what the reviewer asked.

Data are the lightweight released files (nodes/edges/connected_components),
not the 88+GB background graph. Case-control sampling is used because illicit
components are ~2.3% of the release; we keep all illicit and match an equal
number of random licit components per seed, and report the prior.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.models import SAGE  # noqa: E402
from src.engine import set_all_seeds  # noqa: E402

DATA = ROOT / "data" / "elliptic2"
OUT = ROOT / "runs_elliptic2_gnn"


def load_components():
    nodes = pd.read_csv(DATA / "nodes.csv")
    edges = pd.read_csv(DATA / "edges.csv")
    comps = pd.read_csv(DATA / "connected_components.csv")
    Xemb = np.load(DATA / "elliptic2_subgraph_embeddings.npy").astype(np.float32)
    y = np.load(DATA / "elliptic2_subgraph_labels.npy").astype(int)
    comps = comps.sort_values("ccId").reset_index(drop=True)
    assert Xemb.shape[0] == len(comps) == len(y)
    label_map = dict(zip(comps.ccId, y))
    illicit_cc = comps.ccId[y == 1].to_numpy()
    licit_cc = comps.ccId[y == 0].to_numpy()
    return nodes, edges, comps, Xemb, label_map, illicit_cc, licit_cc


def build_graphs(nodes, edges, comps, Xemb, label_map, selected_cc):
    """One PyG Data per component; node features are structural + pooled view."""
    cl2cc = dict(zip(nodes.clId, nodes.ccId))
    sel = set(int(c) for c in selected_cc)
    edges = edges[edges.clId1.map(cl2cc).isin(sel) & edges.clId2.map(cl2cc).isin(sel)].copy()
    edges["cc"] = edges.clId1.map(cl2cc)
    e_by_cc = {cc: g for cc, g in edges.groupby("cc")}
    n_by_cc = {cc: g for cc, g in nodes[nodes.ccId.isin(sel)].groupby("ccId")}
    cc_index = {int(c): i for i, c in enumerate(comps.ccId.to_numpy())}
    graphs = []
    for cc in selected_cc:
        cc = int(cc)
        nd = n_by_cc.get(cc)
        if nd is None or len(nd) < 2:
            continue
        ids = nd.clId.to_numpy()
        id2local = {cl: i for i, cl in enumerate(ids)}
        ed = e_by_cc.get(cc)
        src, dst = [], []
        if ed is not None:
            for a, b in zip(ed.clId1.to_numpy(), ed.clId2.to_numpy()):
                if a in id2local and b in id2local:
                    src.append(id2local[a]); dst.append(id2local[b])
        n = len(ids)
        deg = np.zeros(n, np.float32); indeg = np.zeros(n, np.float32); outdeg = np.zeros(n, np.float32)
        for a, b in zip(src, dst):
            outdeg[a] += 1; indeg[b] += 1; deg[a] += 1; deg[b] += 1
        f = np.column_stack([np.log1p(deg), np.log1p(indeg), np.log1p(outdeg),
                             np.log1p(np.asarray(src, float).size * np.ones(n))]).astype(np.float32)
        # time proxy = median txId of this component's edges (for split only)
        tmed = float(np.median(ed.txId.to_numpy())) if ed is not None and len(ed) else 0.0
        emb = Xemb[cc_index[cc]]
        graphs.append(dict(cc=cc, f=f, src=src, dst=dst, emb=emb,
                           y=label_map[cc], t=tmed, n=n))
    return graphs


def make_tensors(graphs, view, direction):
    data = []
    for g in graphs:
        if direction == "incoming":
            # incoming-only edges: keep original directed order as-is (source -> target)
            src, dst = g["src"][:], g["dst"][:]
        else:
            src = g["src"] + g["dst"]  # symmetrise
            dst = g["dst"] + g["src"]
        if len(src) == 0:
            src, dst = [0], [0]  # self-loop fallback for isolated nodes
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        if view == "FULL":
            # append the shared pooled embedding to every node (broadcast)
            x = np.concatenate([g["f"], np.tile(g["emb"], (g["n"], 1))], axis=1)
        else:
            x = g["f"]
        data.append(Data(x=torch.tensor(x, dtype=torch.float), edge_index=edge_index,
                         y=float(g["y"])))
    return data


_CACHE = {}
def get_graphs(smoke):
    key = "smoke" if smoke else "full"
    if key not in _CACHE:
        nodes, edges, comps, Xemb, label_map, illicit, licit = load_components()
        # Fixed case-control sampling for reproducibility across seeds:
        # all illicit + an equal number of licit components (one fixed draw).
        rng = np.random.default_rng(20261130)
        n = 300 if smoke else len(illicit)
        sel = np.concatenate([illicit[:n], rng.choice(licit, n, replace=False)])
        _CACHE[key] = (build_graphs(nodes, edges, comps, Xemb, label_map, sel), label_map)
    return _CACHE[key]


def run(seed, protocol, view, smoke, epochs):
    set_all_seeds(seed)
    torch.set_num_threads(2)
    graphs, label_map = get_graphs(smoke)
    rng = np.random.default_rng(seed)
    if protocol in ("P1",):
        order = rng.permutation(len(graphs))
    else:
        order = np.argsort([g["t"] for g in graphs], kind="stable")
    n = len(order)
    tr, va, te = order[:int(0.6*n)], order[int(0.6*n):int(0.8*n)], order[int(0.8*n):]
    direction = "sym" if protocol in ("P1", "P2") else "incoming"
    use_view = "LOCAL" if protocol == "P4" else view
    data = make_tensors([graphs[i] for i in order], use_view, direction)
    in_dim = data[0].x.shape[1]
    model = SAGE(in_dim, hidden=32, dropout=0.3, num_layers=2, aggr="mean")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    def idx_batch(indices):
        return [data[i] for i in indices]
    def probs(indices):
        model.eval(); out = []
        with torch.no_grad():
            for i in indices:
                d = data[i]
                h, _ = model(d.x, d.edge_index)
                out.append(float(h.mean(dim=0).view(1).sigmoid()))
        return np.asarray(out)
    y = np.asarray([float(d.y) for d in data])
    best = -1; best_state = None
    for ep in range(epochs):
        model.train()
        for i in tr:
            d = data[i]
            h, _ = model(d.x, d.edge_index)
            logit = h.mean(dim=0).view(1)
            loss = F.binary_cross_entropy_with_logits(logit, torch.tensor([d.y], dtype=torch.float))
            opt.zero_grad(); loss.backward(); opt.step()
        pv = probs(va)
        auc = average_precision_score(y[va], pv) if len(np.unique(y[va])) > 1 else 0.5
        if auc > best:
            best = auc; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pt = probs(te)
    return dict(seed=seed, protocol=protocol, view=use_view, direction=direction,
                n_components=n, prior=float(y[te].mean()),
                pr_auc=float(average_precision_score(y[te], pt)),
                ap_val=float(best))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    protocols = ["P1", "P2", "P3", "P4"]
    rows = []
    nseeds = 2 if a.smoke else a.seeds
    for s in range(nseeds):
        for p in protocols:
            t0 = time.time()
            r = run(s, p, "FULL", a.smoke, a.epochs if not a.smoke else 2)
            r["sec"] = round(time.time() - t0, 2)
            rows.append(r)
            print(f"seed={s} {p} pr_auc={r['pr_auc']:.4f} ({r['sec']}s)", flush=True)
    df = pd.DataFrame(rows)
    name = "smoke" if a.smoke else "full"
    df.to_csv(OUT / f"analysis_elliptic2_gnn_{name}.csv", index=False)
    summary = df.groupby("protocol").pr_auc.agg(["mean", "std", "count"]).reset_index()
    summary.to_csv(OUT / f"analysis_elliptic2_gnn_{name}_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

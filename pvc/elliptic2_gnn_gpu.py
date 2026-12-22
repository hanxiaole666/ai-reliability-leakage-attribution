# -*- coding: utf-8 -*-
"""E40 (GPU): Elliptic2 neural replication of the protocol effect.

Vectorised batched version: all 5,526 labelled components are packed into ONE
PyG Batch, so each epoch is a single GPU forward/backward instead of 5,526
Python-level loops. Protocol arms differ only in edge_index (sym/incoming) and
node features (LOCAL 4-d / FULL 134-d). This makes a 10-seed x 4-protocol x
10-epoch run finish in minutes on a consumer GPU rather than hours on CPU.

Same scientific design and fixed case-control sample as pvc/elliptic2_gnn.py:
all 2,763 illicit components + 2,763 fixed-seed licit components.
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.utils import scatter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.models import SAGE  # noqa: E402
from src.engine import set_all_seeds  # noqa: E402

DATA = ROOT / "data" / "elliptic2"
OUT = ROOT / "runs_elliptic2_gnn"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_pack():
    nodes = pd.read_csv(DATA / "nodes.csv")
    edges = pd.read_csv(DATA / "edges.csv")
    comps = pd.read_csv(DATA / "connected_components.csv").sort_values("ccId").reset_index(drop=True)
    Xemb = np.load(DATA / "elliptic2_subgraph_embeddings.npy").astype(np.float32)
    y = np.load(DATA / "elliptic2_subgraph_labels.npy").astype(int)
    cc_index = {int(c): i for i, c in enumerate(comps.ccId.to_numpy())}
    illicit = comps.ccId[y == 1].to_numpy()
    licit = comps.ccId[y == 0].to_numpy()
    rng = np.random.default_rng(20261130)
    sel = np.concatenate([illicit, rng.choice(licit, len(illicit), replace=False)])

    cl2cc = dict(zip(nodes.clId, nodes.ccId))
    selset = set(int(c) for c in sel)
    edges = edges[edges.clId1.map(cl2cc).isin(selset)].copy()
    edges["cc"] = edges.clId1.map(cl2cc)
    e_by_cc = {cc: g for cc, g in edges.groupby("cc")}
    n_by_cc = {cc: g for cc, g in nodes[nodes.ccId.isin(selset)].groupby("ccId")}

    xs, ys, ts = [], [], []
    edge_lists = []  # (cc_local_src, cc_local_dst) per component
    ptr = [0]
    node_count = 0
    for cc in sel:
        cc = int(cc)
        nd = n_by_cc.get(cc)
        if nd is None or len(nd) < 2:
            continue
        ids = nd.clId.to_numpy()
        id2local = {cl: i for i, cl in enumerate(ids)}
        ed = e_by_cc.get(cc)
        s, d = [], []
        if ed is not None:
            for a, b in zip(ed.clId1.to_numpy(), ed.clId2.to_numpy()):
                if a in id2local and b in id2local:
                    s.append(id2local[a]); d.append(id2local[b])
        n = len(ids)
        deg = np.zeros(n, np.float32); indeg = np.zeros(n, np.float32); outdeg = np.zeros(n, np.float32)
        for a, b in zip(s, d):
            outdeg[a] += 1; indeg[b] += 1; deg[a] += 1; deg[b] += 1
        base = np.column_stack([np.log1p(deg), np.log1p(indeg), np.log1p(outdeg),
                                np.full(n, np.log1p(len(s)), np.float32)]).astype(np.float32)
        emb = Xemb[cc_index[cc]]
        full = np.concatenate([base, np.tile(emb, (n, 1))], axis=1).astype(np.float32)
        xs.append(full); ys.append(float(y[cc_index[cc]]))
        ts.append(float(np.median(ed.txId.to_numpy())) if ed is not None and len(ed) else 0.0)
        edge_lists.append((np.asarray(s, np.int64), np.asarray(d, np.int64)))
        node_count += n
        ptr.append(node_count)

    x_full = torch.tensor(np.concatenate(xs, axis=0), dtype=torch.float)
    y = torch.tensor(ys, dtype=torch.float)
    t = np.asarray(ts)
    batch = torch.tensor(np.repeat(np.arange(len(ys)), np.diff(ptr)), dtype=torch.long)
    return dict(x_full=x_full, base_dim=4, y=y, t=t, batch=batch,
                edge_lists=edge_lists, ptr=ptr, n_comp=len(ys))


def edge_index_for(pack, direction):
    ptr = pack["ptr"]; edges = pack["edge_lists"]
    srcs, dsts = [], []
    for i, (s, d) in enumerate(edges):
        off = ptr[i]
        if len(s) == 0:
            srcs.append(np.array([off], np.int64)); dsts.append(np.array([off], np.int64))
        elif direction == "incoming":
            srcs.append(s + off); dsts.append(d + off)
        else:
            srcs.append(np.concatenate([s, d]) + off)
            dsts.append(np.concatenate([d, s]) + off)
    return torch.tensor([np.concatenate(srcs), np.concatenate(dsts)], dtype=torch.long)


def run(seed, protocol, pack, epochs, smoke):
    set_all_seeds(seed)
    torch.set_num_threads(2)
    n = pack["n_comp"]
    if protocol == "P1":
        order = np.random.default_rng(seed).permutation(n)
    else:
        order = np.argsort(pack["t"], kind="stable")
    tr = order[:int(0.6*n)]; va = order[int(0.6*n):int(0.8*n)]; te = order[int(0.8*n):]
    dtr = torch.tensor(tr, dtype=torch.long, device=DEV)
    dva = torch.tensor(va, dtype=torch.long, device=DEV)
    dte = torch.tensor(te, dtype=torch.long, device=DEV)
    direction = "sym" if protocol in ("P1", "P2") else "incoming"
    x = pack["x_full"][:, :pack["base_dim"]] if protocol == "P4" else pack["x_full"]
    x = x.to(DEV)
    ei = edge_index_for(pack, direction).to(DEV)
    batch = pack["batch"].to(DEV)
    y = pack["y"].to(DEV)
    model = SAGE(x.shape[1], hidden=32, dropout=0.3, num_layers=2, aggr="mean").to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ptr = torch.tensor(pack["ptr"], dtype=torch.long, device=DEV)

    def comp_pred():
        model.eval()
        with torch.no_grad():
            h, _ = model(x, ei)
            return scatter(h, batch, dim=0, reduce="mean").squeeze(-1).sigmoid()

    best = -1; best_state = None
    for ep in range(epochs):
        model.train()
        h, _ = model(x, ei)
        logit = scatter(h, batch, dim=0, reduce="mean").squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logit[dtr], y[dtr])
        opt.zero_grad(); loss.backward(); opt.step()
        p = comp_pred()
        auc = float(average_ap(y[dva].cpu().numpy(), p[dva].cpu().numpy()))
        if auc > best:
            best = auc; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p = comp_pred()
    return dict(seed=seed, protocol=protocol, view="LOCAL" if protocol == "P4" else "FULL",
                direction=direction, n_components=n, prior=float(y[dte].mean().cpu()),
                pr_auc=float(average_ap(y[dte].cpu().numpy(), p[dte].cpu().numpy())),
                ap_val=float(best), device=str(DEV))


def average_ap(y, p):
    from sklearn.metrics import average_precision_score
    return average_precision_score(y, p) if len(np.unique(y)) > 1 else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    print(f"device={DEV}", flush=True)
    t0 = time.time()
    pack = build_pack()
    print(f"built pack: {pack['n_comp']} components, {pack['x_full'].shape[0]} nodes, "
          f"{time.time()-t0:.1f}s", flush=True)
    rows = []
    nseeds = 2 if a.smoke else a.seeds
    eps = 3 if a.smoke else a.epochs
    for s in range(nseeds):
        for pname in ["P1", "P2", "P3", "P4"]:
            t1 = time.time()
            r = run(s, pname, pack, eps, a.smoke)
            r["sec"] = round(time.time() - t1, 2)
            rows.append(r)
            print(f"seed={s} {pname} pr_auc={r['pr_auc']:.4f} ({r['sec']}s)", flush=True)
    df = pd.DataFrame(rows)
    tag = "smoke" if a.smoke else "full"
    df.to_csv(OUT / f"analysis_elliptic2_gnn_{tag}.csv", index=False)
    s = df.groupby("protocol").pr_auc.agg(["mean", "std", "count"]).reset_index()
    s.to_csv(OUT / f"analysis_elliptic2_gnn_{tag}_summary.csv", index=False)
    print(s.to_string(index=False)); print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

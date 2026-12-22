# -*- coding: utf-8 -*-
"""E40b provenance probe for Reviewer 1 (R1-M2 / R3).

Two controls on the SAME chronological / symmetric-edge split to separate a
genuine protocol effect from a pooled-feature label shortcut:

  P2      chrono / sym / FULL          (as published)
  P2L     chrono / sym / LOCAL         (pooled embedding removed)
  P2S     chrono / sym / FULL-shuffled (pooled embedding permuted ACROSS components)

If P2 drops to chance under P2S, the 130-d pooled columns carry component-label
information; if P2 stays above P2S, the split effect is not fully explained by
that shortcut. P2L isolates the contribution of the pooled block directly.
Case-control sample and all seeds match E40 exactly.
"""
from __future__ import annotations

import os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.models import SAGE  # noqa: E402
from src.engine import set_all_seeds  # noqa: E402
from pvc.elliptic2_gnn_gpu import build_pack, edge_index_for, DEV, average_ap  # noqa: E402

OUT = ROOT / "runs_elliptic2_gnn"


def run(seed, arm, pack, epochs):
    set_all_seeds(seed)
    torch.set_num_threads(2)
    n = pack["n_comp"]
    order = np.argsort(pack["t"], kind="stable")  # chronological for all arms
    tr = order[:int(0.6*n)]; va = order[int(0.6*n):int(0.8*n)]; te = order[int(0.8*n):]
    dtr = torch.tensor(tr, dtype=torch.long, device=DEV)
    dva = torch.tensor(va, dtype=torch.long, device=DEV)
    dte = torch.tensor(te, dtype=torch.long, device=DEV)
    x = pack["x_full"].clone()
    base = pack["base_dim"]
    if arm == "P2L":
        x = x[:, :base]
    elif arm == "P2S":
        # Permute the 130-d pooled VECTOR across components, then re-broadcast it
        # to that component's nodes. The vector is constant within a component,
        # so we shuffle at component level to keep node counts consistent.
        rng = np.random.default_rng(seed + 90000)
        perm = rng.permutation(n)
        ptr = pack["ptr"]
        pooled = x[:, base:].cpu().numpy().copy()
        comp_vec = np.stack([pooled[ptr[i]] for i in range(n)])  # (n,130)
        shuffled = comp_vec[perm]
        for i in range(n):
            s0, s1 = ptr[i], ptr[i+1]
            pooled[s0:s1] = shuffled[i]
        x[:, base:] = torch.tensor(pooled, dtype=torch.float)
    x = x.to(DEV)
    ei = edge_index_for(pack, "sym").to(DEV)
    batch = pack["batch"].to(DEV)
    y = pack["y"].to(DEV)
    model = SAGE(x.shape[1], hidden=32, dropout=0.3, num_layers=2, aggr="mean").to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def pred():
        model.eval()
        with torch.no_grad():
            h, _ = model(x, ei)
            return scatter(h, batch, dim=0, reduce="mean").squeeze(-1).sigmoid()

    best = -1; state = None
    for _ in range(epochs):
        model.train()
        h, _ = model(x, ei)
        logit = scatter(h, batch, dim=0, reduce="mean").squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logit[dtr], y[dtr])
        opt.zero_grad(); loss.backward(); opt.step()
        p = pred()
        auc = float(average_ap(y[dva].cpu().numpy(), p[dva].cpu().numpy()))
        if auc > best:
            best = auc; state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    p = pred()
    return dict(seed=seed, arm=arm, pr_auc=float(average_ap(y[dte].cpu().numpy(), p[dte].cpu().numpy())),
                test_prior=float(y[dte].mean().cpu()), device=str(DEV))


def main():
    t0 = time.time()
    pack = build_pack()
    print(f"pack {pack['n_comp']} comps, device {DEV}, {time.time()-t0:.1f}s", flush=True)
    rows = []
    for s in range(10):
        for arm in ["P2", "P2L", "P2S"]:
            r = run(s, arm, pack, 10)
            rows.append(r)
            print(f"seed={s} {arm} pr_auc={r['pr_auc']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "analysis_elliptic2_gnn_probe.csv", index=False)
    s = df.groupby("arm").pr_auc.agg(["mean", "std"]).reset_index()
    s.to_csv(OUT / "analysis_elliptic2_gnn_probe_summary.csv", index=False)
    print(s.to_string(index=False)); print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

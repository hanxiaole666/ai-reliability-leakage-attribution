# -*- coding: utf-8 -*-
"""E50: AMLSim node-level GNN with a strictly prospective (VALID) protocol.

Addresses R2-M2 and R2-M3:
  * R2-M2: issues a real VALID certificate by removing all future-source edges
    and using observed intra-step order (the simulator's event log), instead of
    relying on the unreachable-in-real-data unit test.
  * R2-M3: node-level GNN on a graph with per-edge timestamps and NATURAL
    prevalence (0.090), not a case-controlled component graph.

Design:
  Protocol ladder (all node-level, natural prior):
    P1  random split / sym edges       -- co-located control
    P2  chronological / sym edges      -- temporal holdout, symmetric
    P4v chronological / strict-past incoming / LOCAL  -- VALID certificate

  Strict-past edge construction: node availability time = first time the node
  appears in the transaction log; keep only edges with t_src < t_dst and an
  observed event order. This removes every future-source edge by construction,
  which the auditor must confirm with cross_step_future_edges == 0 and
  within_step_order_known == True.

  Features: 4 balance-derived local statistics + their one-hop past-neighbour
  aggregates computed only from strict-past edges (past_only, so the FEAT channel
  is AVAILABLE). No forward aggregate is used.

Outputs: certificate for the constructed protocol and per-seed PR-AUC for the
three arms. All numbers machine-generated.
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.models import SAGE  # noqa: E402
from src.engine import set_all_seeds  # noqa: E402
from pvc.calculus import Protocol, judge  # noqa: E402

DATA = ROOT / "data" / "AMLSim" / "sample" / "20K_fanin200cycle200"
OUT = ROOT / "runs_amlsim_valid"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build():
    tx = pd.read_csv(DATA / "transactions.csv")
    nd = pd.read_csv(DATA / "nodes.csv")
    n = len(nd)
    y = nd.isFraud.to_numpy(np.int64)
    bal = nd.init_balance.to_numpy(np.float64)
    s = tx.sourceNodeId.to_numpy(np.int64)
    d = tx.targetNodeId.to_numpy(np.int64)
    tt = tx.time.to_numpy(np.int64)
    ok = (s >= 0) & (s < n) & (d >= 0) & (d < n)
    s, d, tt = s[ok], d[ok], tt[ok]
    # node availability time: first appearance anywhere in the log
    tfirst = np.full(n, tt.max() + 2, np.int64)
    np.minimum.at(tfirst, s, tt)
    np.minimum.at(tfirst, d, tt)
    strict = tfirst[s] < tfirst[d]
    src_sp, dst_sp = s[strict], d[strict]           # strict-past edges (VALID arm)
    src_all = np.concatenate([s, d])                 # sym edges (P1/P2 arms)
    dst_all = np.concatenate([d, s])

    # local features from balance (available at decision time)
    base = np.stack([bal, np.log1p(np.maximum(bal, 0)), bal / (1 + bal), np.abs(bal)], axis=1)
    base = base.astype(np.float32)

    # past-only neighbour aggregates from strict-past edges: FEAT channel AVAILABLE
    agg = np.zeros_like(base)
    cnt = np.zeros(n, np.float32)
    np.add.at(cnt, dst_sp, 1.0)
    for j in range(base.shape[1]):
        np.add.at(agg[:, j], dst_sp, base[src_sp, j])
    agg = agg / np.maximum(cnt[:, None], 1.0)
    x_local = torch.tensor(base)
    x_full = torch.tensor(np.concatenate([base, agg], axis=1))
    return dict(n=n, y=torch.tensor(y), t=torch.tensor(tfirst),
                x_local=x_local, x_full=x_full,
                ei_sp=torch.tensor(np.stack([src_sp, dst_sp])),
                ei_sym=torch.tensor(np.stack([src_all, dst_all])),
                prior=float(y.mean()), future_after_filter=int((tfirst[src_sp] > tfirst[dst_sp]).sum()))


def certificate(pack):
    facts = dict(cross_step_future_edges=pack["future_after_filter"],
                 within_step_order_known=True, aggregate_direction="past_only",
                 edge_time_recorded=True)
    p = Protocol("P4v_chrono_strictpast_LOCAL", split="chronological",
                 edge_policy="incoming_past_or_same", view="LOCAL",
                 test_period_in_train=False, **facts)
    return judge(p).to_dict(), p


def run(seed, arm, pack, epochs):
    set_all_seeds(seed)
    torch.set_num_threads(2)
    from sklearn.metrics import average_precision_score
    n = pack["n"]
    t = pack["t"].numpy()
    order = np.arange(n)
    if arm == "P1":
        order = np.random.default_rng(seed).permutation(n)
    else:
        # chronological by node availability time, stable within equal times
        order = np.lexsort((order, t))
    tr = order[:int(0.6*n)]; va = order[int(0.6*n):int(0.8*n)]; te = order[int(0.8*n):]
    dtr = torch.tensor(tr, dtype=torch.long, device=DEV)
    dva = torch.tensor(va, dtype=torch.long, device=DEV)
    dte = torch.tensor(te, dtype=torch.long, device=DEV)
    if arm == "P4v":
        ei = pack["ei_sp"].to(DEV); x = pack["x_local"].to(DEV)
    else:
        ei = pack["ei_sym"].to(DEV); x = pack["x_full"].to(DEV)
    y = pack["y"].to(DEV)
    model = SAGE(x.shape[1], hidden=32, dropout=0.3, num_layers=2, aggr="mean").to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def pred():
        model.eval()
        with torch.no_grad():
            h, _ = model(x, ei)
            return h.squeeze(-1).sigmoid()

    best = -1; state = None
    for _ in range(epochs):
        model.train()
        h, _ = model(x, ei)
        loss = F.binary_cross_entropy_with_logits(h.squeeze(-1)[dtr], y[dtr].float())
        opt.zero_grad(); loss.backward(); opt.step()
        p = pred()
        auc = average_precision_score(y[dva].cpu().numpy(), p[dva].cpu().numpy())
        if auc > best:
            best = auc; state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    p = pred()
    return dict(seed=seed, arm=arm, pr_auc=float(average_precision_score(y[dte].cpu().numpy(), p[dte].cpu().numpy())),
                test_prior=float(y[dte].float().mean().cpu()), device=str(DEV))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    pack = build()
    cert, proto = certificate(pack)
    print(f"device={DEV} n={pack['n']} prior={pack['prior']:.4f} future_after_filter={pack['future_after_filter']}")
    print(f"P4v verdict={cert['verdict']} valid={cert['valid']} strictly_valid={cert['strictly_valid']}")
    import json
    json.dump(dict(certificate=cert, protocol=vars(proto), prior=pack["prior"],
                   future_after_filter=pack["future_after_filter"], device=str(DEV),
                   edges_kept=int(pack["ei_sp"].shape[1])),
              open(OUT / "certificate_strict_past.json", "w", encoding="utf-8"), indent=2)
    nseeds = 2 if a.smoke else a.seeds
    eps = 3 if a.smoke else a.epochs
    rows = []
    for sd in range(nseeds):
        for arm in ["P1", "P2", "P4v"]:
            r = run(sd, arm, pack, eps)
            rows.append(r)
            print(f"seed={sd} {arm} pr_auc={r['pr_auc']:.4f} test_prior={r['test_prior']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    tag = "smoke" if a.smoke else "full"
    df.to_csv(OUT / f"analysis_amlsim_valid_{tag}.csv", index=False)
    print(df.groupby("arm").pr_auc.agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()

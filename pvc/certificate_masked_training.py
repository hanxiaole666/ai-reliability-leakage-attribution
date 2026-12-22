# -*- coding: utf-8 -*-
"""E60: Certificate-masked training as a learning-system primitive (R2-M1).

R2-M1 asks for a downstream procedure whose DESIGN CHANGES because of the
certificate, beyond a reporting wrapper. This experiment makes the A1 verdict
an operational training constraint:

    * an auditor that finds FUTURE-source edges masks those edges out of the
      training graph (certificate-masked training);
    * an auditor-ignorant baseline trains on the symmetric graph that includes
      those future-source edges.

Both are then DEPLOYED and evaluated on the same strictly prospective graph
(past-only edges). If certificate-masked training is a real primitive, the
model whose design changed should degrade less when moved to the prospective
deployment graph than the model that trained on leaked edges.

This is deliberately different from RAC-SAGE, whose gate is LEARNED from data
and was a negative result. Here the mask is a deterministic consequence of the
certificate, not a trainable parameter.

Design:
    train edges  in {sym_all, strict_past_certified}
    eval  edges  in {sym_all, strict_past_certified}   (deployment = strict_past)
    split        chronological by node availability time (same for all)
    features     LOCAL (4 balance stats) for both; no aggregate confound
    10 seeds, 10 epochs, RTX 2060, natural prior ~0.090

Outputs: 2x2 train-eval PR-AUC table and the deployment-gap statistic.
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.models import SAGE  # noqa: E402
from src.engine import set_all_seeds  # noqa: E402
from pvc.amlsim_valid_gnn import build  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = ROOT / "runs_cert_masked"


def run(seed, train_edge, eval_edge, pack, epochs):
    set_all_seeds(seed)
    torch.set_num_threads(2)
    n = pack["n"]
    t = pack["t"].numpy()
    order = np.arange(n)
    order = np.lexsort((order, t))          # chronological deployment
    tr = order[:int(0.6*n)]; va = order[int(0.6*n):int(0.8*n)]; te = order[int(0.8*n):]
    dtr = torch.tensor(tr, dtype=torch.long, device=DEV)
    dva = torch.tensor(va, dtype=torch.long, device=DEV)
    dte = torch.tensor(te, dtype=torch.long, device=DEV)
    x = pack["x_local"].to(DEV)
    y = pack["y"].to(DEV)
    ei_train = (pack["ei_sym"] if train_edge == "sym" else pack["ei_sp"]).to(DEV)

    model = SAGE(x.shape[1], hidden=32, dropout=0.3, num_layers=2, aggr="mean").to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def pred_on(ei, idx):
        model.eval()
        with torch.no_grad():
            h, _ = model(x, ei)
            return h.squeeze(-1).sigmoid()[idx].cpu().numpy()

    # validation uses the SAME edge policy as training (design choice under that protocol)
    ei_val = ei_train
    best = -1; state = None
    for _ in range(epochs):
        model.train()
        h, _ = model(x, ei_train)
        loss = F.binary_cross_entropy_with_logits(h.squeeze(-1)[dtr], y[dtr].float())
        opt.zero_grad(); loss.backward(); opt.step()
        pv = pred_on(ei_val, dva)
        auc = average_precision_score(y[dva].cpu().numpy(), pv)
        if auc > best:
            best = auc; state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)

    # deployment evaluation: both models evaluated on the SAME strict-past graph
    ei_eval = (pack["ei_sym"] if eval_edge == "sym" else pack["ei_sp"]).to(DEV)
    pt = pred_on(ei_eval, dte)
    return dict(seed=seed, train_edge=train_edge, eval_edge=eval_edge,
                pr_auc=float(average_precision_score(y[dte].cpu().numpy(), pt)),
                test_prior=float(y[dte].float().mean().cpu()), device=str(DEV))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    pack = build()
    print(f"device={DEV} n={pack['n']} prior={pack['prior']:.4f} "
          f"sym_edges={pack['ei_sym'].shape[1]} strict_edges={pack['ei_sp'].shape[1]}", flush=True)
    nseeds = 2 if a.smoke else a.seeds
    eps = 3 if a.smoke else a.epochs
    rows = []
    for sd in range(nseeds):
        for tr_e in ["sym", "strict"]:
            for ev_e in ["sym", "strict"]:
                r = run(sd, tr_e, ev_e, pack, eps)
                rows.append(r)
                print(f"seed={sd} train={tr_e} eval={ev_e} pr_auc={r['pr_auc']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    tag = "smoke" if a.smoke else "full"
    df.to_csv(OUT / f"analysis_cert_masked_{tag}.csv", index=False)
    s = df.groupby(["train_edge", "eval_edge"]).pr_auc.agg(["mean", "std"])
    print(s.to_string())
    # deployment statistic: sym-trained deployed on strict graph vs cert-trained
    p = df.pivot_table(index="seed", columns=["train_edge", "eval_edge"], values="pr_auc")
    dep_sym = p[("sym", "strict")] - p[("sym", "sym")]
    dep_cert = p[("strict", "strict")] - p[("strict", "sym")]
    print(f"deployment drop sym-trained (strict - sym eval): {dep_sym.mean():.4f}")
    print(f"deployment drop cert-trained (strict - sym eval): {dep_cert.mean():.4f}")


if __name__ == "__main__":
    main()

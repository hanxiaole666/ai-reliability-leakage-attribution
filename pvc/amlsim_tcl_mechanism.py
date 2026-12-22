# -*- coding: utf-8 -*-
"""E50b: AMLSim within-graph co-location mechanism control (review-hardened).

Review-driven changes over the first version:
  * renamed cross-graph -> within-graph (same 20,000-node sample, one fold, one prior);
  * report the ACTUAL neighbour counts per strategy, because same-step has many
    neighbours while strict-past has almost none -- the "no causal signal" reading
    is otherwise confounded with "no causal neighbours to average";
  * add a COUNT-MATCHED control: subsample same-step neighbours down to the strict-past
    count per node and recompute AP, so the comparison holds neighbour count fixed;
  * node-level bootstrap CI for the contrast, replacing a seed-level CI that was
    nearly deterministic (the feature rule is fixed, seeds only tie-break the split);
  * report excess AP over prior (the manuscript's single lift convention), not a ratio.

All neighbour labels are drawn from the TRAIN fold only, so no test label leaks.
The same-step feature uses co-located neighbours whose labels are available because
those nodes appear in training; this is split channel S acting through label channel L.
"""
from __future__ import annotations

import argparse, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "AMLSim" / "sample" / "20K_fanin200cycle200"
OUT = ROOT / "runs_amlsim_tcl"


def partner_lists(t, s, d, ytr):
    """For each node: list of train-fold-labelled same-step and strict-past partner labels."""
    n = len(ytr)
    same = [[] for _ in range(n)]
    past = [[] for _ in range(n)]
    for tt in np.unique(t):
        m = t == tt
        ss, dd = s[m], d[m]
        for u, v in zip(ss, dd):
            if ytr[v] >= 0: same[u].append(ytr[v])
            if ytr[u] >= 0: same[v].append(ytr[u])
    pm = t[s] < t[d]
    for u, v in zip(s[pm], d[pm]):
        if ytr[u] >= 0: past[v].append(ytr[u])
    return same, past


def rate_from(lists):
    n = len(lists); out = np.zeros(n); counts = np.zeros(n)
    for i, lab in enumerate(lists):
        if lab:
            out[i] = float(np.mean(lab)); counts[i] = len(lab)
    return out, counts


def run(seed):
    tx = pd.read_csv(DATA / "transactions.csv"); nd = pd.read_csv(DATA / "nodes.csv")
    n = len(nd); y = nd.isFraud.to_numpy(np.int64)
    s = tx.sourceNodeId.to_numpy(np.int64); d = tx.targetNodeId.to_numpy(np.int64); t = tx.time.to_numpy(np.int64)
    ok = (s >= 0) & (s < n) & (d >= 0) & (d < n); s, d, t = s[ok], d[ok], t[ok]
    tfirst = np.full(n, t.max() + 2, np.int64)
    np.minimum.at(tfirst, s, t); np.minimum.at(tfirst, d, t)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), tfirst))
    tr = order[:int(0.6 * n)]; te = order[int(0.8 * n):]
    train_mask = np.zeros(n, bool); train_mask[tr] = True
    ytr = np.where(train_mask, y, -1).astype(np.float64)
    same, past = partner_lists(t, s, d, ytr)

    C, c_same = rate_from(same)
    H, c_past = rate_from(past)
    # count-matched: cap same-step neighbours at each node's own strict-past count
    Cm = np.zeros(n)
    rng2 = np.random.default_rng(seed + 50000)
    for i, lab in enumerate(same):
        if lab and c_past[i] > 0:
            k = min(len(lab), int(c_past[i]))
            pick = rng2.choice(np.asarray(lab), size=k, replace=False)
            Cm[i] = float(np.mean(pick))

    apC = float(average_precision_score(y[te], C[te]))
    apH = float(average_precision_score(y[te], H[te]))
    apCm = float(average_precision_score(y[te], Cm[te]))
    prior_te = float(y[te].mean())

    # node-level bootstrap CIs on the test fold (fixed split, seed 0). Both contrasts use
    # the SAME resampled node indices, so the unmatched-vs-matched comparison is paired.
    yt = y[te]; cc = C[te]; hh = H[te]; cm = Cm[te]
    boot = np.empty(1000); boot_pair = np.empty(1000); brng = np.random.default_rng(20261130)
    for b in range(1000):
        idx = brng.integers(0, len(yt), len(yt))
        if len(np.unique(yt[idx])) < 2:
            boot[b] = np.nan; boot_pair[b] = np.nan
        else:
            ap_c = average_precision_score(yt[idx], cc[idx])
            ap_m = average_precision_score(yt[idx], cm[idx])
            boot[b] = ap_c - average_precision_score(yt[idx], hh[idx])
            boot_pair[b] = ap_c - ap_m   # paired: does count-matching reduce AP?
    boot = boot[~np.isnan(boot)]; boot_pair = boot_pair[~np.isnan(boot_pair)]

    return dict(seed=seed, ap_colocation=apC, ap_causal=apH, ap_count_matched=apCm,
                contrast=apC - apH, contrast_count_matched=apCm - apH,
                match_reduction=apC - apCm,
                excess_colocation=apC - prior_te, excess_causal=apH - prior_te,
                excess_count_matched=apCm - prior_te, test_prior=prior_te,
                mean_neighbors_same=float(c_same.mean()), median_neighbors_same=float(np.median(c_same)),
                mean_neighbors_past=float(c_past.mean()), median_neighbors_past=float(np.median(c_past)),
                boot_lo=float(np.percentile(boot, 2.5)), boot_hi=float(np.percentile(boot, 97.5)),
                pair_lo=float(np.percentile(boot_pair, 2.5)), pair_hi=float(np.percentile(boot_pair, 97.5)),
                train_n=len(tr), test_n=len(te), dataset_prior=float(y.mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    seeds = range(2) if a.smoke else range(10)
    rows = [run(sd) for sd in seeds]
    df = pd.DataFrame(rows)
    tag = "smoke" if a.smoke else "full"
    df.to_csv(OUT / f"analysis_amlsim_tcl_{tag}.csv", index=False)
    print(df[["ap_colocation", "ap_causal", "ap_count_matched", "contrast",
              "contrast_count_matched", "test_prior",
              "mean_neighbors_same", "mean_neighbors_past"]].mean().round(4).to_string())
    s0 = df[df.seed == 0].iloc[0]
    print(f"seed0 node-bootstrap contrast 95% CI: [{s0.boot_lo:.4f},{s0.boot_hi:.4f}]")
    print(f"seed0 paired reduction AP(C)-AP(Cm)={s0.match_reduction:.4f}, "
          f"node-bootstrap 95% CI [{s0.pair_lo:.4f},{s0.pair_hi:.4f}]")


if __name__ == "__main__":
    main()

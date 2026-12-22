# -*- coding: utf-8 -*-
"""Generate E50 (AMLSim VALID protocol) table LaTeX from result CSV + certificate.

Honest framing (review-driven): all arms are near chance, so the raw PR-AUC gap is
confounded by the P1/P2 test-prior difference (~0.024 of the 0.026 gap). We report
lift over each arm's own test prior and state that no arm shows detection signal.
"""
from __future__ import annotations

import io, json, os
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "runs_amlsim_valid", "analysis_amlsim_valid_full.csv")
C = os.path.join(ROOT, "runs_amlsim_valid", "certificate_strict_past.json")
DESC = {"P1": "P1 random / sym / FULL (co-located)",
        "P2": "P2 chrono / sym / FULL",
        "P4v": "P4v chrono / strict-past / LOCAL (VALID)"}


def main():
    d = pd.read_csv(F)
    c = json.load(open(C, encoding="utf-8"))
    p = d.pivot(index="seed", columns="arm", values="pr_auc")
    pri = d.pivot(index="seed", columns="arm", values="test_prior")
    s = d.groupby("arm").pr_auc.agg(["mean", "std"])
    # single lift convention: excess AP over each arm's own test prior
    lift = {a: float((p[a] - pri[a]).mean()) for a in ["P1", "P2", "P4v"]}
    lift_gap = (p.P1 - pri.P1) - (p.P2 - pri.P2)
    lg = float(lift_gap.mean()); lgp = int((lift_gap > 0).sum())
    lp = float(wilcoxon(p.P1 - pri.P1, p.P2 - pri.P2, alternative="greater").pvalue)
    prior_gap = float((pri.P1 - pri.P2).mean())
    verdict = c["certificate"]["verdict"]
    lines = [r"\begin{table*}[!t]",
             r"\caption{E50: node-level AMLSim auxiliary certificate (dataset prevalence "
             r"$%.3f$, $n=20{,}000$, ten seeds, at most ten epochs, one RTX 2060). P4v uses "
             r"strictly past incoming edges (%s retained, zero future-source) and is issued "
             r"\textsc{%s} by the auditor, demonstrating that the affirmative branch is "
             r"reachable when per-edge time exists. All three arms are near chance, so we report "
             r"excess AP over each arm's test prior (the single lift convention; $0$ is chance). "
             r"The raw P1--P2 gap contains a test-prior difference of $%.4f$; the excess gap is "
             r"$%.4f$ and is not significant (%d/10 seeds, exact Wilcoxon $p=%.3f$). E50 is "
             r"therefore evidence that the certificate is attainable, not a detection-performance "
             r"replication.}"
             % (c["prior"], f"{c['edges_kept']:,}", verdict, prior_gap, lg, lgp, lp),
             r"\label{tab:amlsimvalid}", r"\centering\small",
             r"\begin{tabular}{lccc}", r"\toprule",
             r"Protocol & PR-AUC (mean $\pm$ SD) & test prior & excess over prior \\", r"\midrule"]
    for arm in ["P1", "P2", "P4v"]:
        lines.append("%s & $%.4f \\pm %.4f$ & $%.3f$ & $%.3f$ \\\\" %
                     (DESC[arm], s.loc[arm, "mean"], s.loc[arm, "std"],
                      d[d.arm == arm].test_prior.mean(), lift[arm]))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    tex = "\n".join(lines) + "\n"
    for sub in ["tifs_v3", "neurocomputing"]:
        io.open(os.path.join(ROOT, "submission", sub, "amlsim_valid_table.tex"), "w", encoding="utf-8").write(tex)
    print(tex)


if __name__ == "__main__":
    main()

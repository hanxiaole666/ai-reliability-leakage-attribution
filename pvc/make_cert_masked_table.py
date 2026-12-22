# -*- coding: utf-8 -*-
"""Generate E60 certificate-masked training table (honest: effect not significant)."""
from __future__ import annotations

import io, os
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "runs_cert_masked", "analysis_cert_masked_full.csv")


def main():
    d = pd.read_csv(F)
    s = d.groupby(["train_edge", "eval_edge"]).pr_auc.agg(["mean", "std"])
    p = d.pivot_table(index="seed", columns=["train_edge", "eval_edge"], values="pr_auc")
    ds = p[("sym", "strict")] - p[("sym", "sym")]
    dc = p[("strict", "strict")] - p[("strict", "sym")]
    advantage = float((ds - dc).mean())
    pv = float(wilcoxon(ds, dc, alternative="greater").pvalue)
    npos = int((ds > dc).sum())
    lines = [r"\begin{table*}[!t]",
             r"\caption{E60 certificate-masked training (AMLSim, natural prior $\approx0.064$, "
             r"ten seeds, LOCAL view). Training on the auditor-masked strict-past graph is a "
             r"downstream procedure whose design changes with the certificate. Deploying both "
             r"models on the same strict-past graph, themasked-trained model loses $%.4f$ "
             r"PR-AUC relative to its in-policy score versus $%.4f$ for the model trained on "
             r"future-containing symmetric edges; the advantage is directional but NOT "
             r"significant ($%d/10$ seeds, exact Wilcoxon $p=%.3f$). We report this as a "
             r"boundary result: the certificate is actionable, but a training benefit is not "
             r"established at this budget.}"
             % (abs(dc.mean()), abs(ds.mean()), npos, pv),
             r"\label{tab:certmask}", r"\centering\small",
             r"\begin{tabular}{llcc}", r"\toprule",
             r"Train edges & Deploy edges & PR-AUC (mean $\pm$ SD) & drop \\", r"\midrule"]
    for te, ee, lbl in [("sym", "sym", "symmetric (future-containing)"),
                        ("sym", "strict", "symmetric (future-containing)"),
                        ("strict", "sym", "auditor-masked strict-past"),
                        ("strict", "strict", "auditor-masked strict-past")]:
        drop = (p[(te, "strict")] - p[(te, "sym")]).mean() if ee == "strict" else 0.0
        lines.append("%s & %s & $%.4f \\pm %.4f$ & %s \\\\" %
                     (lbl, "strict-past (prospective)" if ee == "strict" else "symmetric",
                      s.loc[(te, ee), "mean"], s.loc[(te, ee), "std"],
                      "$%.4f$" % drop if ee == "strict" else "--"))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    tex = "\n".join(lines).replace("themasked", "the masked") + "\n"
    for sub in ["tifs_v3", "neurocomputing"]:
        io.open(os.path.join(ROOT, "submission", sub, "cert_masked_table.tex"), "w", encoding="utf-8").write(tex)
    print(tex)


if __name__ == "__main__":
    main()

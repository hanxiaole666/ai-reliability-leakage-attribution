# -*- coding: utf-8 -*-
"""Generate the E40b pooled-feature provenance table from the probe CSV."""
from __future__ import annotations

import io, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "runs_elliptic2_gnn", "analysis_elliptic2_gnn_probe.csv")
DESC = {"P2": "P2 chrono / sym / FULL",
        "P2L": "P2 chrono / sym / LOCAL (pooled removed)",
        "P2S": "P2 chrono / sym / FULL, pooled permuted"}


def main():
    d = pd.read_csv(F)
    s = d.groupby("arm").pr_auc.agg(["mean", "std"]).reindex(["P2", "P2L", "P2S"])
    lines = [r"\begin{table*}[!t]",
             r"\caption{E40b pooled-feature provenance probe on the same chronological / "
             r"symmetric-edge split and the same case-control sample as E40 (ten seeds). "
             r"Removing the 130-d pooled block (P2L) or permuting it across components "
             r"(P2S) both reduce PR-AUC to chance-level for this prior, showing that the "
             r"P2--P4 aggregate-removal step is carried by pooled features rather than by "
             r"message passing. The P1--P2 split contrast in \tabref{tab:elliptic2gnn} is "
             r"unaffected because the pooled block is present in both arms.}",
             r"\label{tab:elliptic2probe}", r"\centering\small",
             r"\begin{tabular}{lcc}", r"\toprule",
             r"Arm & PR-AUC (mean $\pm$ SD) & test prior \\", r"\midrule"]
    for arm in ["P2", "P2L", "P2S"]:
        lines.append("%s & $%.4f \\pm %.4f$ & $%.3f$ \\\\" %
                     (DESC[arm], s.loc[arm, "mean"], s.loc[arm, "std"], d[d.arm == arm].test_prior.mean()))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    tex = "\n".join(lines) + "\n"
    for sub in ["tifs_v3", "neurocomputing"]:
        out = os.path.join(ROOT, "submission", sub, "elliptic2_probe_table.tex")
        io.open(out, "w", encoding="utf-8").write(tex)
    print(tex)


if __name__ == "__main__":
    main()

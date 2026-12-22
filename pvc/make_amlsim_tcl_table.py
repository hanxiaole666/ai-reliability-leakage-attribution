# -*- coding: utf-8 -*-
"""Generate E50b (AMLSim within-graph mechanism control) table LaTeX.

Review-hardened: within-graph label, neighbour counts, count-matched control,
node-level bootstrap CI, excess-over-prior convention, and L-as-carrier-of-S note.
"""
from __future__ import annotations

import io, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "runs_amlsim_tcl", "analysis_amlsim_tcl_full.csv")


def main():
    d = pd.read_csv(F)
    cols = ["ap_colocation", "ap_causal", "ap_count_matched", "contrast",
            "contrast_count_matched", "test_prior", "dataset_prior",
            "mean_neighbors_same", "mean_neighbors_past",
            "excess_colocation", "excess_causal", "excess_count_matched"]
    m = d[cols].mean()
    s0 = d[d.seed == 0].iloc[0]
    cap = (
        r"\caption{E50b: within-graph co-location mechanism control on the AMLSim simulator "
        r"(one sample of $n=20{,}000$, one held-out chronological fold, one test prior). "
        r"This is \emph{within-graph}, not cross-graph: E40 alone is the second-graph result. "
        r"Both features use neighbour labels from the training fold only; the same-step feature "
        r"is available because co-located nodes appear in training, so split channel $S$ acts "
        r"through label channel $L$ and this is not an independent $L$ effect. "
        f"Dataset prevalence ${m.dataset_prior:.3f}$, realized test-fold prior "
        f"${m.test_prior:.4f}$. "
        f"Same-step neighbours average ${m.mean_neighbors_same:.1f}$ per node versus "
        f"${m.mean_neighbors_past:.1f}$ for strict-past, so raw AP (${m.ap_colocation:.4f}$ vs "
        f"${m.ap_causal:.4f}$) conflates information with neighbour count. Count-matching "
        f"same-step neighbours down to the strict-past count reduces AP to "
        f"${m.ap_count_matched:.4f}$: the count-matched contrast is ${m.contrast_count_matched:.4f}$ "
        f"versus ${m.contrast:.4f}$ unmatched. Because matching can only reduce the "
        f"${m.mean_neighbors_same:.1f}$-neighbour arm to ${m.mean_neighbors_past:.1f}$ and never "
        f"enrich the causal arm, this matched contrast is a one-sided lower bound, not an "
        f"unbiased estimate of the channel effect. Excess over prior is "
        f"${m.excess_colocation:.4f}$ (same-step), "
        f"${m.excess_causal:.4f}$ (causal), ${m.excess_count_matched:.4f}$ (count-matched). "
        f"A node-level bootstrap on the test fold gives a 95\\% CI "
        f"$[{s0.boot_lo:.4f},{s0.boot_hi:.4f}]$ for the unmatched contrast. A paired bootstrap of "
        f"the AP reduction caused by count-matching gives ${s0.match_reduction:.4f}$ with CI "
        f"$[{s0.pair_lo:.4f},{s0.pair_hi:.4f}]$ (same resampled nodes), so the neighbour-count "
        f"contribution is positive by a paired test rather than inferred by comparing two "
        f"separate intervals. Because the feature rule is deterministic, seed-to-seed variation "
        r"is negligible and we make no seed-level significance claim.}"
    )
    lines = [r"\begin{table*}[!t]", cap,
             r"\label{tab:amlsimtcl}", r"\centering\small",
             r"\begin{tabular}{lcc}", r"\toprule",
             r"Feature / control & AP on test fold & mean neighbours \\", r"\midrule",
             f"Co-location (same-step) & ${m.ap_colocation:.4f}$ & ${m.mean_neighbors_same:.1f}$ \\\\",
             f"Causal history (strict-past) & ${m.ap_causal:.4f}$ & ${m.mean_neighbors_past:.1f}$ \\\\",
             f"Co-location, count-matched & ${m.ap_count_matched:.4f}$ & ${m.mean_neighbors_past:.1f}$ \\\\",
             r"\midrule",
             f"Contrast unmatched & ${m.contrast:.4f}$ & -- \\\\",
             f"Contrast count-matched & ${m.contrast_count_matched:.4f}$ & -- \\\\",
             r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    tex = "\n".join(lines) + "\n"
    for sub in ["tifs_v3", "neurocomputing"]:
        io.open(os.path.join(ROOT, "submission", sub, "amlsim_tcl_table.tex"), "w", encoding="utf-8").write(tex)
    print(tex)


if __name__ == "__main__":
    main()

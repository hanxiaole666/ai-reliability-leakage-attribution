# -*- coding: utf-8 -*-
"""ESWA table compression (idempotent).

1. Move four body tables (p2p3, e16seeds, decomp30, sota) to tables_appendix.tex.
   38/39/40 (temporal/evolve/amlsimfolds) are already in the appendix.
2. Merge calib+priorshift into one two-panel table* labelled tab:calib.
3. Merge sig+ops into one two-panel table* labelled tab:sig.
The manuscript prose is untouched; references to the removed labels are
redirected by build_v3.py (priorshift -> calib, ops -> sig).
"""
from __future__ import annotations
import io, os

HERE = os.path.dirname(os.path.abspath(__file__))
VDIR = os.path.join(HERE, "..", "submission", "tifs_v3")
TB = os.path.join(VDIR, "tables.tex")
AP = os.path.join(VDIR, "tables_appendix.tex")


def table_block(s, label):
    i = s.find(r"\label{tab:" + label + "}")
    if i < 0:
        return None
    b = s.rfind(r"\begin{table", 0, i)
    e = s.find(r"\end{table}", i)
    e = e + len(r"\end{table}") if e > 0 else -1
    if b < 0 or e < 0:
        return None
    return b, e, s[b:e]


def panel_from_block(block, sub_label):
    """Turn a standalone table block into a caption-less tabular panel."""
    body = block[block.find(r"\begin{tabular}"):block.rfind(r"\end{tabular}") + len(r"\end{tabular}")]
    cap_i = block.find(r"\caption{")
    title = ""
    if cap_i >= 0:
        j = block.find("}", cap_i)
        title = block[cap_i + len(r"\caption{"):j]
    # drop the auxiliary label entirely; keep a plain bold subheading
    return title, body


def main():
    s = io.open(TB, encoding="utf-8").read()
    ap = io.open(AP, encoding="utf-8").read()

    # ---- 1. move four tables to appendix ---------------------------------
    moved = []
    for lab in ["p2p3", "e16seeds", "decomp30", "sota"]:
        blk = table_block(s, lab)
        if not blk:
            print("skip move (already moved):", lab)
            continue
        b, e, block = blk
        s = s[:b] + s[e:]
        ap = ap.rstrip() + "\n\n" + block.strip() + "\n"
        moved.append(lab)

    # ---- 2. merge calib + priorshift -------------------------------------
    c = table_block(s, "calib")
    p = table_block(s, "priorshift")
    if c and p:
        b1, e1, _ = c
        b2, e2, _ = p
        start = min(b1, b2); end = max(e1, e2)
        t1, body1 = panel_from_block(c[2], "calib")
        t2, body2 = panel_from_block(p[2], "priorshift")
        merged = (
            r"\begin{table*}[!t]" + "\n"
            r"\caption{Calibration on the held-out test split. (a) Validation-only calibration, "
            r"single seed 0 (\tabref{tab:calib10} gives ten-seed means). (b) Best-case prior reweighting "
            r"from validation prior 0.148 to test prior 0.063, single seed 0.}" + "\n"
            r"\label.tab.calib." + "\n"
            r"\centering\scriptsize" + "\n"
            r"\begin{minipage}[t]{0.48\linewidth}\centering" + "\n"
            r"\textbf{(a) Validation-only calibration}\\[2pt]" + "\n" + body1 + "\n"
            r"\end{minipage}\hfill" + "\n"
            r"\begin{minipage}[t]{0.48\linewidth}\centering" + "\n"
            r"\textbf{(b) Prior reweighting (seed 0)}\\[2pt]" + "\n" + body2 + "\n"
            r"\end{minipage}" + "\n"
            r"\end{table*}" + "\n"
        ).replace(r"\label.tab.calib.", r"\label{tab:calib}")
        s = s[:start] + merged + s[end:]
        print("merged calib+priorshift")
    else:
        print("merge calib/priorshift: already done or missing")

    # ---- 3. merge sig + ops ----------------------------------------------
    sg = table_block(s, "sig")
    op = table_block(s, "ops")
    if sg and op:
        b1, e1, _ = sg
        b2, e2, _ = op
        start = min(b1, b2); end = max(e1, e2)
        t1, body1 = panel_from_block(sg[2], "sig")
        t2, body2 = panel_from_block(op[2], "ops")
        merged = (
            r"\begin{table*}[!t]" + "\n"
            r"\caption{(a) Paired significance tests against XGBoost (ten seeds; displayed $\Delta$ "
            r"values use rounded endpoint means). (b) Operational metrics under P4-LOCAL (ten seeds).}" + "\n"
            r"\label{tab:sig}" + "\n"
            r"\centering\scriptsize" + "\n"
            r"\begin{minipage}[t]{0.52\linewidth}\centering" + "\n"
            r"\textbf{(a) Paired significance tests}\\[2pt]" + "\n" + body1 + "\n"
            r"\end{minipage}\hfill" + "\n"
            r"\begin{minipage}[t]{0.44\linewidth}\centering" + "\n"
            r"\textbf{(b) Operational metrics}\\[2pt]" + "\n" + body2 + "\n"
            r"\end{minipage}" + "\n"
            r"\end{table*}" + "\n"
        )
        s = s[:start] + merged + s[end:]
        print("merged sig+ops")
    else:
        print("merge sig/ops: already done or missing")

    io.open(TB, "w", encoding="utf-8").write(s)
    io.open(AP, "w", encoding="utf-8").write(ap)
    print("moved to appendix:", moved)


if __name__ == "__main__":
    main()

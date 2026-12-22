# -*- coding: utf-8 -*-
"""ESWA graphical abstract: triptych (four protocols / decomposition / decision)."""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "..", "EM_upload", "eswa_submission")
os.makedirs(OUT, exist_ok=True)

fig = plt.figure(figsize=(13, 5.6), dpi=200)
ax = fig.add_axes([0.01, 0.02, 0.98, 0.94])
ax.set_xlim(0, 130); ax.set_ylim(0, 100); ax.axis("off")

ax.text(65, 96, "One model, four information sets, three verdicts",
        ha="center", va="center", fontsize=17, fontweight="bold", color="#1a1a1a")

def panel(x, title):
    ax.text(x + 20, 87, title, ha="center", fontsize=12, fontweight="bold", color="#2c3e50")
    b = FancyBboxPatch((x, 14), 40, 68, boxstyle="round,pad=0.5,rounding_size=2",
                       linewidth=1.2, edgecolor="#b8c0cc", facecolor="none")
    ax.add_patch(b)

# Left: same model, four protocols, bar gradient 0.919 -> 0.582
panel(2, "Same GraphSAGE, four protocols")
ax.text(22, 80, "Elliptic PR-AUC", ha="center", fontsize=10, color="#555")
bars = [("P1", 0.919), ("P2", 0.898), ("P4", 0.582), ("P4v*", 0.582)]
for i, (lab, v) in enumerate(bars):
    y = 72 - i * 13
    ax.text(6, y, lab, fontsize=10.5, fontweight="bold", color="#2c3e50", va="center")
    ax.barh(y, v * 27, left=13, height=6, color="#5b8db8" if lab != "P4v*" else "#7fb3d5")
    ax.text(13 + v * 27 + 0.6, y, f"{v:.3f}", fontsize=9.5, color="#333", va="center")
ax.text(22, 20, "* simulator trace (VALID)", ha="center", fontsize=9, color="#1e8449")

# Middle: 0.418 decomposition + three-valued badges
panel(45, "Split gap decomposed at fixed view")
ax.text(65, 79, "0.418 total gap", ha="center", fontsize=11, fontweight="bold", color="#2c3e50")
seg = [("co-location 0.397", 0.397, "#c0392b"),
       ("prior + residual", 0.021, "#d68910")]
left = 47
for name, w, c in seg:
    width = max(w / 0.418 * 36, 2.5)
    ax.barh(71, width, left=left, height=7, color=c)
    left += width
ax.text(65, 63, "0.397 co-location + prior/residual + 0.021",
        ha="center", fontsize=9, color="#444")
ax.text(65, 54, "Three-valued certificate:", ha="center", fontsize=10, color="#2c3e50")
for j, (v, c) in enumerate([("INVALID", "#c0392b"), ("QUALIFIED", "#d68910"), ("VALID", "#1e8449")]):
    x = 48 + j * 12
    b = FancyBboxPatch((x, 42), 10.5, 7, boxstyle="round,pad=0.2,rounding_size=1.5",
                       linewidth=1.1, edgecolor=c, facecolor="none")
    ax.add_patch(b)
    ax.text(x + 5.25, 45.5, v, ha="center", va="center", fontsize=8.3, fontweight="bold", color=c)
ax.text(65, 32, "0.397 / 0.418 share robust across views;", ha="center", fontsize=9, color="#444")
ax.text(65, 26, "excess over prior 0.0042 (p=0.278)", ha="center", fontsize=9, color="#444")
ax.text(65, 20, "count-matched contrast 0.0200", ha="center", fontsize=9, color="#444")

# Right: SIGN / BLOCK decision box + missing evidence
panel(88, "Decision: sign or block")
ax.text(108, 79, "P4 on released Elliptic:", ha="center", fontsize=10, color="#444")
b = FancyBboxPatch((96, 57), 24, 16, boxstyle="round,pad=0.4,rounding_size=2",
                   linewidth=1.6, edgecolor="#d68910", facecolor="none")
ax.add_patch(b)
ax.text(108, 68, "BLOCK", ha="center", va="center", fontsize=14, fontweight="bold", color="#d68910")
ax.text(108, 61, "QUALIFIED", ha="center", va="center", fontsize=9.5, color="#d68910")
ax.text(108, 49, "Missing evidence:", ha="center", fontsize=10, color="#2c3e50")
ax.text(108, 42, "intra-step timestamp", ha="center", fontsize=9.5, color="#333")
ax.text(108, 36, "for same-step edges", ha="center", fontsize=9.5, color="#333")
ax.text(108, 27, "With event order (simulator):", ha="center", fontsize=9, color="#444")
b = FancyBboxPatch((98, 19), 20, 6, boxstyle="round,pad=0.2,rounding_size=1.5",
                   linewidth=1.2, edgecolor="#1e8449", facecolor="none")
ax.add_patch(b)
ax.text(108, 22, "SIGN  /  VALID", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1e8449")

ax.text(65, 6, "Same model, four information sets, 0.337 PR-AUC apart.",
        ha="center", fontsize=11.5, fontweight="bold", color="#1a1a1a")

pdf = os.path.join(OUT, "graphical_abstract.pdf")
png = os.path.join(OUT, "graphical_abstract.png")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")
fig.savefig(png, bbox_inches="tight", facecolor="white")
print("wrote", pdf, png)

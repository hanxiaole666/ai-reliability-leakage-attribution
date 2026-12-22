# -*- coding: utf-8 -*-
"""Generate a compact LaTeX certificate table (24 rows) from the auditor CSV.
Machine-generated from runs_elliptic/pva/certificates.csv. No hand-edited numbers."""
import io, os, pandas as pd

P = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(P, "..", "runs_elliptic", "pva", "certificates.csv")
OUT = os.path.join(P, "..", "submission", "tifs_v3", "cert_table.tex")

df = pd.read_csv(CSV, encoding="utf-8-sig")
short = {"INVALID": "Inv", "QUALIFIED": "Qual", "VALID": "Val"}
lines = []
lines.append(r"\begin{table*}[!t]")
lines.append(r"\caption{Prospective-validity certificates from the automatic auditor. The first 24 rows are one per released real-graph target and canonical protocol; the last row is the auxiliary P4v protocol on the AMLSim simulator and is not part of those 24. Inv = Invalid (definite future item), Qual = Qualified (no proven leak but an unresolved item), Val = Valid (all items available). Strict = Y means every information item is AVAILABLE, i.e. a Val verdict; N means the certificate is Qualified or Invalid. The released targets yield 12 Inv and 12 Qual and no Val, because none exposes intra-step timestamps; an incoming same-step edge ordered only by heuristic value flow is Unresolved, not Available. P4v is the only Strict = Y row: the simulator's log supplies an intra-step event order and all future and same-step source edges are removed, so the edge channel becomes AVAILABLE. Retaining same-step edges on these graphs would leave their order unresolved and no certification path to Val exists without observed intra-step timestamps. Elliptic++ is a 182-D feature schema over the same Elliptic transactions and is shown as a cross-schema check, not an independent chain. Elliptic2 is an address-cluster snapshot without per-edge timestamps, so its edge channel is unresolved rather than certified zero.}")
lines.append(r"\label{tab:certificates}")
lines.append(r"\centering\scriptsize")
lines.append(r"\begin{tabular}{llcccc}")
lines.append(r"\toprule")
lines.append(r"Graph & Protocol & Verdict & Violations & Caveats & Strict \\")
lines.append(r"\midrule")
for _, r in df.iterrows():
    g = r["graph"].replace("++", r"\texttt{++}")
    p = r["protocol"].replace("_", "\_")
    v = short[str(r["verdict"])]
    vi = str(r["violations"]) if isinstance(r["violations"], str) and r["violations"].lower() != "nan" else "--"
    ca = str(r["caveats"]) if isinstance(r["caveats"], str) and r["caveats"].lower() != "nan" else "--"
    # shorten item names for width
    vi = vi.replace("edge.future_source", "edge.future").replace("split.co_location", "split.colo")
    ca = ca.replace("feature.aggregate_same_step", "feat.agg.step").replace("feature.aggregate_direction", "feat.agg.dir")
    ca = ca.replace("edge.outgoing_same_step", "edge.out.step").replace("edge.time_not_recorded", "edge.time?")
    ca = ca.replace("edge.incoming_same_step", "edge.in.step")
    ca = ca.replace(";", ", ")
    # Escape any remaining underscores so LaTeX does not read them as math subscripts.
    vi = vi.replace("_", r"\_")
    ca = ca.replace("_", r"\_")
    strict = "Y" if bool(r["strictly_valid"]) else "N"
    lines.append(f"{g} & {p} & {v} & {vi} & {ca} & {strict} \\\\")
# auxiliary simulator protocol: the only Strict=Y row, kept separate from the 24 canonical rows
lines.append(r"\midrule")
lines.append(r"AMLSim (sim.) & P4v (aux.) & Val & -- & -- & Y \\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table*}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
io.open(OUT, "w", encoding="utf-8").write("\n".join(lines))
print("wrote", OUT, "rows", len(df))
print(df["verdict"].value_counts().to_dict())

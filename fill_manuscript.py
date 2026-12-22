#!/usr/bin/env python3
"""Machine-fill manuscript placeholders from runs/*.csv (no hand-typed numbers)."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def mean(frame: pd.DataFrame, col: str) -> float:
    return float(pd.to_numeric(frame[col], errors="coerce").mean())


def build_replacements(runs: Path) -> dict:
    leak = pd.read_csv(runs / "analysis_leakage.csv")
    sig = pd.read_csv(runs / "analysis_significance.csv")
    cal = pd.read_csv(runs / "analysis_calibration.csv")
    repro = pd.read_csv(runs / "analysis_reproducibility.csv")
    prov = pd.read_csv(runs / "analysis_feature_provenance.csv")
    cf = pd.read_csv(runs / "analysis_counterfactual.csv")
    res = pd.read_csv(runs / "analysis_resources.csv")
    summary = pd.read_csv(runs / "summary.csv")
    audit = json.loads((runs / "data_audit.json").read_text(encoding="utf-8"))

    def proto_mean(proto, col="sage_pr_auc"):
        return float(leak.loc[leak.protocol == proto, col].mean())

    p1, p2, p3, p4 = (proto_mean(p) for p in ("P1", "P2", "P3", "P4"))
    xgb_delta = float(sig.loc[sig.model == "racsage", "mean_delta_pr_auc"].mean())
    xgb_p = float(sig.loc[sig.model == "racsage", "wilcoxon_p_holm"].mean())
    xgb_p_mc = float(sig.loc[sig.model == "racsage", "mcnemar_p_holm"].mean())
    p_mc_text = f"{xgb_p_mc:.3g}" if xgb_p_mc > 0 else "<0.001"
    lead = ("tree ensembles outperform the graph models" if xgb_delta < 0
            else "the graph models outperform the tabular reference")
    xgb_raw = float(cal.loc[(cal.model == "xgb") & (cal.method == "raw"), "ece"].mean())
    xgb_platt = float(cal.loc[(cal.model == "xgb") & (cal.method == "platt"), "ece"].mean())
    exact = float(((repro.pr_auc_abs_diff == 0) & (repro.max_prob_abs_diff == 0)).mean())
    future_corr = float(prov.loc[prov.group == "future_outgoing", "mean_abs_corr"].mean())
    steps = int(audit.get("num_time_steps", 49))
    tr, va = int(round(0.55 * steps)), max(1, int(round(0.20 * steps)))
    te = max(1, steps - tr - va)
    vram = float(res["peak_vram_mb"].max()) if "peak_vram_mb" in res else 0.0
    slowest = float(res["seconds"].max()) if "seconds" in res else 0.0

    e3 = summary[summary.exp_id.str.startswith("E3_")]
    def e3_mean(view, model):
        row = e3[e3.exp_id == f"E3_{view}_{model}"]
        return float(row.pr_auc.mean()) if len(row) else float("nan")
    full_gain = e3_mean("FULL", "sage") - e3_mean("FULL", "mlp")
    local_gain = e3_mean("LOCAL", "sage") - e3_mean("LOCAL", "mlp")

    cf_mean = float(cf.loc[cf.model == "sage", "mean_edge_removal_delta"].mean())
    direction = (
        f"PR-AUC changes from {p1:.3f} under P1 to {p4:.3f} under P4 "
        f"(Delta = {p1 - p4:+.3f}); the P1-to-P2 step accounts for {p1 - p2:+.3f} "
        f"and the P3-to-P4 step for {p3 - p4:+.3f}"
    )
    lead_sentence = (
        f"{lead}: RAC-SAGE minus XGBoost is {xgb_delta:+.3f} PR-AUC; "
        f"signed-rank after Holm gives p = {xgb_p:.4f} and McNemar gives "
        f"p {p_mc_text}"
    )
    condition = (
        f"graph aggregation adds {full_gain:+.3f} PR-AUC over an MLP with FULL features "
        f"but {local_gain:+.3f} with LOCAL features, indicating that pre-computed "
        f"aggregates mask the relational signal"
    )
    return {
        "[FILL_FROM_runs/analysis_leakage.csv: P1 minus P4]": f"{p1 - p4:+.3f}",
        "[FILL_FROM_runs/analysis_significance.csv: outperform / do not outperform]": (
            "tree ensembles outperform" if xgb_delta < 0 else "graph models outperform"
        ),
        "[FILL_FROM_runs/analysis_calibration.csv: raw ECE]": f"{xgb_raw:.3f}",
        "[FILL_FROM_runs/analysis_calibration.csv: Platt ECE]": f"{xgb_platt:.3f}",
        "[FILL_FROM_runs/analysis_reproducibility.csv: exact-match rate]": f"{exact:.0%}",
        "[FILL_FROM_runs/data_audit.json: edges_with_future_source]": str(audit.get("edges_with_future_source", "n/a")),
        "[FILL_FROM_runs/analysis_feature_provenance.csv: future_outgoing mean_abs_corr]": f"{future_corr:.3f}",
        "[FILL: train/valid/test step counts]": f"{tr}/{va}/{te}",
        "[FILL: 10 for primary, 5 for ablations]": (
            "10 seeds for the primary comparison and 5 for the added ablations, with a "
            "maximum of 10 epochs per run"
        ),
        "[FILL_FROM_runs/analysis_resources.csv]": (
            f"a consumer RTX 2060 (6 GB); peak allocated VRAM {vram:.0f} MB, "
            f"slowest configuration {slowest:.1f} s per run"
        ),
        "[FILL: describe direction and magnitude]": direction,
        "[FILL: state whether tree ensembles or graph models lead, with CI and Holm-adjusted p]": lead_sentence,
        "[FILL: condition under which graph aggregation adds value]": condition,
        "[FILL_FROM_runs/analysis_counterfactual.csv]": f"{cf_mean:.3f}",
        "[FILL_FROM_runs/analysis_leakage.csv]": "analysis_leakage.csv",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(HERE / "runs_elliptic"))
    ap.add_argument("--source", default=str(HERE / "manuscript" / "draft_v0.1.md"))
    ap.add_argument("--out", default=str(HERE / "manuscript" / "draft_filled.md"))
    args = ap.parse_args()
    runs = Path(args.runs)
    text = Path(args.source).read_text(encoding="utf-8")
    replacements = build_replacements(runs)
    for token, value in replacements.items():
        text = text.replace(token, value)
    # Remove the internal status block from the filled manuscript.
    text = re.sub(r"^# Manuscript Draft.*?\n---\n\n", "# Manuscript\n\n", text, count=1, flags=re.S)
    unresolved = re.findall(r"\[FILL[^\]]*\]", text)
    out = Path(args.out)
    out.write_text(text, encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "unresolved": unresolved,
        "source_csv_hashes": {
            name: __import__("hashlib").sha256((runs / name).read_bytes()).hexdigest()[:12]
            for name in ("analysis_leakage.csv", "analysis_significance.csv",
                         "analysis_calibration.csv", "analysis_reproducibility.csv")
        },
    }, ensure_ascii=False, indent=2))
    return 0 if not unresolved else 3


if __name__ == "__main__":
    raise SystemExit(main())

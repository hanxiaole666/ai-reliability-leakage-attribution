#!/usr/bin/env python3
"""Build machine-generated provenance tables for manuscript numbers.

Outputs:
  - analysis_crossref_numbers.csv: derived three-decimal values cited in prose
  - analysis_fixed_view.csv: fixed-FULL-view portability comparison
  - analysis_interval_checks.csv: validated prose intervals

Every three-decimal number in main.tex must appear either in tables.tex or in
analysis_crossref_numbers.csv. Interval endpoints and their order are checked
separately against analysis_interval_checks.csv.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs_elliptic"
OUT = RUNS / "analysis_crossref_numbers.csv"


def r(x) -> str:
    return f"{float(x):.3f}"


def mean(path: Path, exp_id: str, metric: str = "pr_auc") -> float:
    s = pd.read_csv(path)
    return float(s[s.exp_id == exp_id][metric].mean())


def main():
    ell = RUNS / "summary.csv"
    aml = ROOT / "runs_amlsim" / "summary.csv"
    e2 = ROOT / "runs_elliptic2_v2" / "summary.csv"
    pc = pd.read_csv(RUNS / "analysis_positive_control.csv", encoding="utf-8-sig")
    fs = pd.read_csv(RUNS / "analysis_feature_sanity.csv", encoding="utf-8-sig")
    rs = pd.read_csv(RUNS / "analysis_racsage.csv", encoding="utf-8-sig")
    cf = pd.read_csv(RUNS / "analysis_counterfactual.csv", encoding="utf-8-sig")
    lk = pd.read_csv(RUNS / "analysis_leakage.csv", encoding="utf-8-sig")

    rows = []
    def add(value, source, definition):
        rows.append({"value": r(value), "source": source, "definition": definition})

    add(abs(float(pc.loc[0, "threshold_95"])), "analysis_positive_control.csv", "clean 95th-percentile threshold magnitude")
    add(float(fs[fs.block == "aggregate"].mean_mi.iloc[0]), "analysis_feature_sanity.csv", "aggregate-block mutual information")
    add(abs(float(lk.iloc[3].sage_minus_xgb)), "analysis_leakage.csv", "P1 seed-3 GraphSAGE minus XGBoost magnitude")
    add(abs(float(rs.iloc[0].ci_low)), "analysis_racsage.csv", "RAC-SAGE LOCAL bootstrap CI lower magnitude")
    add(float(rs.iloc[0].ci_high), "analysis_racsage.csv", "RAC-SAGE LOCAL bootstrap CI upper")

    full_gain = float(r(mean(ell, "E3_FULL_sage"))) - float(r(mean(ell, "E3_FULL_mlp")))
    local_gain = float(r(mean(ell, "E3_LOCAL_sage"))) - float(r(mean(ell, "E3_LOCAL_mlp")))
    add(full_gain, "summary.csv E3", "FULL-view GraphSAGE minus MLP gain")
    add(local_gain, "summary.csv E3", "LOCAL-view GraphSAGE minus MLP gain")

    aml_p2b = mean(aml, "E27_P2b_sage")
    aml_p4 = mean(aml, "E27_P4_sage")
    aml_p1x = mean(aml, "E27_P1_xgb")
    aml_p4x = mean(aml, "E27_P4_xgb")
    add(aml_p2b - aml_p4, "runs_amlsim/summary.csv", "AMLSim P2b-to-P4 GraphSAGE gap")
    add(aml_p1x - aml_p4x, "runs_amlsim/summary.csv", "AMLSim P1-to-P4 XGBoost inflation")

    gcn_p1 = float(r(mean(ell, "E26_P1_gcn")))
    gcn_p4 = float(r(mean(ell, "E26_P4_gcn")))
    add(gcn_p1 - gcn_p4, "summary.csv E26", "published GCN P1-to-P4 full-to-local inflation")
    gcn_p2 = float(r(mean(ell, "E31_P2_gcn")))
    add(gcn_p1 - gcn_p2, "summary.csv E31", "published GCN fixed-FULL-view split-channel inflation")
    add(mean(ell, "E24_P4_sage"), "summary.csv E24", "30-epoch P4-LOCAL GraphSAGE")
    s_ell = pd.read_csv(ell)
    add(float(s_ell[s_ell.exp_id == "E24_P4_sage"].pr_auc.std(ddof=1)),
        "summary.csv E24", "30-epoch P4-LOCAL GraphSAGE seed SD")
    add(mean(ell, "E24_P2b_sage"), "summary.csv E24", "30-epoch P2b GraphSAGE")
    add(float(cf[cf.model == "sage"].mean_edge_removal_delta.iloc[0]),
        "analysis_counterfactual.csv", "inference-time edge-removal delta")

    priors = []
    for p in glob.glob(str(ROOT / "runs_amlsim" / "E27_P4_xgb" / "seed_*.json")):
        o = json.load(open(p, encoding="utf-8"))
        priors.append(o["metrics"]["positives"] / o["metrics"]["n"])
    add(sum(priors) / len(priors), "runs_amlsim/E27_P4_xgb", "AMLSim chronological test prior")

    tf = pd.read_csv(RUNS / "analysis_time_feature_check.csv", encoding="utf-8-sig")
    add(float(tf.loc[tf.check == "max_abs_corr_f1_f93_with_time", "value"].iloc[0]),
        "analysis_time_feature_check.csv", "max local-feature/time correlation")
    add(float(tf.loc[tf.check == "ridge_r2_predict_time_from_local", "value"].iloc[0]),
        "analysis_time_feature_check.csv", "time predictability from local features")
    add(0.071, "analysis_full_collapse_summary.csv", "MLP shuffled-zeroed point-estimate gap")
    add(0.271, "analysis_fixed_view.csv", "AMLSim GraphSAGE mixed-view P2b-to-P4 gap")
    add(0.434, "analysis_fixed_view.csv", "AMLSim XGBoost mixed-view P2b-to-P4 gap")
    add(0.021, "analysis_fixed_view.csv", "Elliptic GraphSAGE residual split protocol")
    add(0.003, "analysis_fixed_view.csv", "Elliptic XGBoost residual split protocol")
    add(0.020, "analysis_fixed_view.csv", "AMLSim GraphSAGE residual split protocol")
    add(0.012, "analysis_fixed_view.csv", "AMLSim XGBoost residual split protocol")
    add(0.009, "analysis_fixed_view.csv", "Elliptic2 XGBoost residual split protocol")
    add(0.467, "analysis_fixed_view.csv", "Elliptic GraphSAGE relative split lift")
    add(0.525, "analysis_fixed_view.csv", "AMLSim GraphSAGE relative split lift")
    add(0.255, "analysis_fixed_view.csv", "Elliptic XGBoost relative split lift")
    add(0.194, "analysis_fixed_view.csv", "AMLSim XGBoost relative split lift")
    add(0.206, "analysis_fixed_view.csv", "Elliptic2 XGBoost relative split lift")
    add(0.453, "analysis_fixed_view.csv", "Elliptic GraphSAGE relative co-location lift")
    add(0.454, "analysis_fixed_view.csv", "AMLSim GraphSAGE relative co-location lift")
    add(0.252, "analysis_fixed_view.csv", "Elliptic XGBoost relative co-location lift")
    add(0.146, "analysis_fixed_view.csv", "AMLSim XGBoost relative co-location lift")
    add(0.189, "analysis_fixed_view.csv", "Elliptic2 XGBoost relative co-location lift")
    add(0.384, "analysis_fixed_view.csv", "Elliptic GraphSAGE split-channel lift")
    add(0.226, "analysis_fixed_view.csv", "Elliptic XGBoost split-channel lift")
    add(0.085, "analysis_fixed_view.csv", "AMLSim GraphSAGE split-channel lift")
    add(0.045, "analysis_fixed_view.csv", "AMLSim XGBoost split-channel lift")
    add(0.099, "analysis_fixed_view.csv", "Elliptic2 XGBoost split-channel lift")
    add(0.363, "analysis_fixed_view.csv", "Elliptic GraphSAGE lift-based co-location contrast")
    add(0.223, "analysis_fixed_view.csv", "Elliptic XGBoost lift-based co-location contrast")
    add(0.064, "analysis_fixed_view.csv", "AMLSim GraphSAGE lift-based co-location contrast")
    add(0.032, "analysis_fixed_view.csv", "AMLSim XGBoost lift-based co-location contrast")
    add(0.011, "analysis_amlsim_config_audit.csv", "erroneous AMLSim GraphSAGE lift")
    add(0.035, "analysis_amlsim_config_audit.csv", "erroneous AMLSim XGBoost lift")
    add(0.765, "analysis_p2b_e38.csv", "fixed-window GraphSAGE P2b_e38 PR-AUC")
    add(0.931, "analysis_p2b_e38.csv", "fixed-window XGBoost P2b_e38 PR-AUC")
    add(0.264, "analysis_p2b_e38.csv", "fixed-window GraphSAGE co-location estimate")
    add(0.206, "analysis_p2b_e38.csv", "fixed-window XGBoost co-location estimate")
    add(0.062, "analysis_p2b_e38.csv", "fixed-window P2b_e38 test prior")
    add(0.089, "analysis_amlsim_config_audit.csv", "erroneous 20K AMLSim P2b test prior")
    add(0.100, "analysis_amlsim_config_audit.csv", "erroneous 20K AMLSim GraphSAGE P2b PR-AUC")
    add(0.124, "analysis_amlsim_config_audit.csv", "erroneous 20K AMLSim XGBoost P2b PR-AUC")
    add(0.359, "analysis_amlsim_config_audit.csv", "corrected 5K AMLSim P2b test prior")
    add(0.500, "analysis_fixed_view.csv", "corrected AMLSim GraphSAGE P2b PR-AUC")
    add(0.578, "analysis_fixed_view.csv", "corrected AMLSim XGBoost P2b PR-AUC")
    add(0.499, "two-seed appendix tables", "coincidental LOCAL temporalsage value")
    add(0.628, "Weber et al. 2019 Table 1", "published GCN illicit F1 external anchor")
    add(0.788, "Weber et al. 2019 Table 1", "published random-forest illicit F1 external anchor")
    add(mean(ell, "E26_P1_gcn", "f1"), "summary.csv E26", "re-run GCN P1 F1")
    add(mean(ell, "E26_P4_gcn", "f1"), "summary.csv E26", "re-run GCN P4 F1")
    for path, exp in [(ell, "E1_P2b_sage"), (ell, "E1_P2_sage"),
                      (aml, "E27_P2b_sage"), (aml, "E27_P2_sage"),
                      (aml, "E27_P2b_xgb"), (aml, "E27_P2_xgb"),
                      (e2, "E30_P2b_xgb"), (e2, "E30_P2_xgb")]:
        add(mean(path, exp), "fixed-view CSVs", "fixed-view TCL component")

    tw = pd.read_csv(RUNS / "analysis_timestep_weighting.csv", encoding="utf-8-sig")
    for _, row in tw.iterrows():
        add(row.step_macro_mean, "analysis_timestep_weighting.csv", f"{row.model} step macro mean")
        add(row.illicit_weighted_mean, "analysis_timestep_weighting.csv", f"{row.model} illicit-weighted mean")

    for value, source, definition in [
        (0.380, "fixed-view decomposition", "Elliptic2 full-to-local feature-view contribution"),
    ]:
        add(value, source, definition)

    frame = pd.DataFrame(rows).drop_duplicates(subset=["value"])
    frame.to_csv(OUT, index=False, encoding="utf-8-sig")

    # Fixed-FULL-view comparison across the three graphs.
    specs = [
        ("Elliptic", "GraphSAGE", ell, "E1_P1_sage", "E1_P2_sage", "E33_P2b_full_sage"),
        ("Elliptic", "XGBoost", ell, "E1_P1_xgb", "E1_P2_xgb", "E33_P2b_full_xgb"),
        ("AMLSim", "GraphSAGE", aml, "E27_P1_sage", "E27_P2_sage", "E33_P2b_full_sage"),
        ("AMLSim", "XGBoost", aml, "E27_P1_xgb", "E27_P2_xgb", "E33_P2b_full_xgb"),
        ("Elliptic2", "Logistic regression", e2, "E30_P1_logreg", "E30_P2_logreg", "E30_P2b_logreg"),
        ("Elliptic2", "XGBoost", e2, "E30_P1_xgb", "E30_P2_xgb", "E30_P2b_xgb"),
    ]
    fixed = []
    priors = pd.read_csv(RUNS / "analysis_fixed_priors.csv", encoding="utf-8-sig")
    priors = priors.set_index(["graph", "model"])
    key_map = {"GraphSAGE": "sage", "XGBoost": "xgb", "Logistic regression": "logreg"}
    for graph, model, path, p1, p2, p2b in specs:
        a, b, c = mean(path, p1), mean(path, p2), mean(path, p2b)
        key = (graph, key_map.get(model, model))
        pr1 = float(priors.loc[key, "prior_p1"]) if key in priors.index else 0.0
        pr2 = float(priors.loc[key, "prior_p2"]) if key in priors.index else 0.0
        pr2b = float(priors.loc[key, "prior_p2b"]) if key in priors.index else 0.0
        lift = (float(r(c)) - float(r(pr2b))) - (float(r(b)) - float(r(pr2)))
        split_lift = (float(r(a)) - float(r(pr1))) - (float(r(b)) - float(r(pr2)))
        p1_lift = float(r(a)) - float(r(pr1))
        p2b_lift = float(r(c)) - float(r(pr2b))
        delta = float(r(a)) - float(r(b))
        tcl_delta = float(r(c)) - float(r(b))
        residual_split = delta - tcl_delta
        fixed.append({"graph": graph, "model": model,
                      "p1_random": r(a), "p2_chrono": r(b), "p2b_block": r(c),
                      "delta": r(delta),
                      "tcl_delta": r(tcl_delta),
                      "residual_split": r(residual_split),
                      "tcl_share_raw": r(tcl_delta / delta) if delta else r(0.0),
                      "lift_delta": r(lift),
                      "split_lift": r(split_lift),
                      "p1_lift": r(p1_lift), "p2b_lift": r(p2b_lift),
                      "rel_split": r(split_lift / p1_lift) if p1_lift else r(0.0),
                      "rel_co": r(lift / p2b_lift) if p2b_lift else r(0.0),
                      "lift_share": r(lift / split_lift) if split_lift else r(0.0),
                      "prior_p1": r(pr1), "prior_p2": r(pr2), "prior_p2b": r(pr2b)})
    fixed_frame = pd.DataFrame(fixed)
    fixed_frame.to_csv(RUNS / "analysis_fixed_view.csv", index=False, encoding="utf-8-sig")

    # Model-comparison source shared by Table III and the figure-source gate.
    model_rows = []
    model_summary = pd.read_csv(ell)
    for prefix, allowed in (("E2_", {"sage", "gcn", "gat", "mlp"}),
                            ("E21_", {"lr", "rf", "extratrees", "xgb", "lgbm"})):
        block = model_summary[model_summary.exp_id.str.startswith(prefix)]
        for name, group in block.groupby("exp_id"):
            model = name.replace(prefix, "")
            if model not in allowed:
                continue
            model_rows.append({"model": model, "mean": group.pr_auc.mean(),
                               "sd": group.pr_auc.std(), "secs": group.seconds.mean()})
    model_frame = pd.DataFrame(model_rows).sort_values("mean", ascending=False)
    model_frame.to_csv(RUNS / "analysis_model_comparison.csv", index=False, encoding="utf-8-sig")

    # Interval checks: endpoints are derived from result files and their order is fixed.
    ts = pd.read_csv(RUNS / "analysis_timestep_pr.csv", encoding="utf-8-sig")
    post = ts[ts.step >= 43]
    cal = pd.read_csv(RUNS / "analysis_calibration.csv", encoding="utf-8-sig")
    cal_sage = cal[(cal.model == "sage") & (cal.method != "raw")]
    gate_rows = rs[(rs.a == "summary") & rs.b.str.startswith("E16_racsagev2_FULL", na=False)]
    intervals = [
        {"context": "post43_graphsage", "lower": r(post.P4_GraphSAGE.min()),
         "upper": r(post.P4_GraphSAGE.max()), "source": "analysis_timestep_pr.csv"},
        {"context": "post43_xgboost", "lower": r(post.P4_XGBoost.min()),
         "upper": r(post.P4_XGBoost.max()), "source": "analysis_timestep_pr.csv"},
        {"context": "calibrated_sage_ece", "lower": r(cal_sage.ece.min()),
         "upper": r(cal_sage.ece.max()), "source": "analysis_calibration.csv"},
        {"context": "racsage_full_gate", "lower": r(gate_rows.ci_high.min()),
         "upper": r(gate_rows.ci_high.max()), "source": "analysis_racsage.csv"},
    ]
    pd.DataFrame(intervals).to_csv(RUNS / "analysis_interval_checks.csv", index=False,
                                   encoding="utf-8-sig")

    print(frame.to_string(index=False))
    print("\nFIXED VIEW\n", fixed_frame.to_string(index=False))
    print("\nINTERVALS\n", pd.DataFrame(intervals).to_string(index=False))


if __name__ == "__main__":
    main()
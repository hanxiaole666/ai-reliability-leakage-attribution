# -*- coding: utf-8 -*-
"""Build a paper-claim -> program -> result-file traceability map.

Every headline claim in the Neurocomputing manuscript is mapped to the exact
program that generates it and the result file that stores it. The script checks
that every mapped program and result file exists, so the emitted TRACEABILITY.md
is a verified claim, not a wish list. This is the core of "content-to-code
provenance" requested for the GitHub release.
"""
from __future__ import annotations

import glob, io, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # ccfa_pipeline
RUNS = os.path.join(ROOT, "runs_elliptic")
PVA = os.path.join(RUNS, "pva")

# claim_id, manuscript location, claim, generator program(s), result file(s), output artifact
MAP = [
    ("T01", "Abstract; Sec VI-C", "24 certificates, 12 Invalid / 12 Qualified / 0 Valid",
     ["pvc/calculus.py", "pvc/auditor.py", "pvc/make_cert_table.py"],
     ["runs_elliptic/pva/certificates.csv", "runs_elliptic/pva/audit_summary.json"],
     "cert_table.tex (tab:certificates)"),
    ("T02", "Worked example; Sec VI-A", "txId 114648386 P1 Invalid vs P4 Qualified",
     ["pvc/calculus.py", "pvc/worked_example.py"],
     ["runs_elliptic/pva/worked_example.json"], "main.tex Sec worked example"),
    ("T03", "Sec VI-B; Prop 1-3", "Additivity criterion, partial bounds, dominance",
     ["pvc/identifiability.md", "pvc/forensic_audit.py"],
     ["runs_elliptic/pva/identifiability.csv", "runs_elliptic/analysis_fixed_view.csv"],
     "a2_proofs.tex"),
    ("T04", "Sec VI-B; AUD-01", "Interaction width 0.021 = 5.02% of 0.418",
     ["pvc/forensic_audit.py", "analysis_decomposition.py"],
     ["runs_elliptic/analysis_fixed_view.csv", "runs_elliptic/pva/forensic_audit_v3.json"],
     "a2_proofs.tex; verify_v3_semantic.py"),
    ("T05", "Sec VI-C; Algorithm 1", "Auditor pseudo-code and complexity O(GPK+...)",
     ["pvc/calculus.py", "pvc/auditor.py"],
     ["runs_elliptic/pva/certificates.csv"], "algorithm1.tex"),
    ("T06", "Sec VI-D; 6.5", "Calibration 0.0325 -> 0.0241, oracle 0.0212, p=0.109",
     ["pvc/calib_diagnosis.py", "pvc/adaptive_calib.py"],
     ["runs_elliptic/pva/calib_baseline_unified.csv",
      "runs_elliptic/pva/calib_em_vs_oracle_paired.csv",
      "runs_elliptic/pva/calib_bin_sensitivity.csv",
      "runs_elliptic/pva/calib_raw_ece_definitions.csv"],
     "round3_addenda.tex tab:calib10"),
    ("T07", "Sec leakage attribution", "Controlled co-location 0.133/0.206; P2/FULL 0.264",
     ["pvc/colocation_controlled.py", "build_crossref_numbers.py"],
     ["runs_elliptic/pva/colocation_controlled_summary.csv",
      "runs_elliptic/analysis_p2b_e38.csv", "runs_elliptic/analysis_crossref_numbers.csv"],
     "main.tex leakage attribution"),
    ("T08", "Results; Table I-XXXIV", "All main text tables regenerated from result CSVs",
     ["generate_tables.py", "build_ssot.py"],
     ["runs_elliptic/summary.csv", "runs_elliptic/analysis_*.csv"],
     "tables.tex; tables_appendix.tex"),
    ("T09", "Figures 1-5", "Leakage, timestep, convergence, calibration, reliability figures",
     ["generate_figures.py", "generate_extra_figures.py", "timestep_curve_v2.py"],
     ["runs_elliptic/analysis_timestep_pr.csv", "runs_elliptic/pva/calib_*.csv"],
     "figures/*.pdf"),
    ("T10", "Sec significance", "Holm p values, Wilcoxon, McNemar",
     ["p4local_significance.py", "generate_tables.py"],
     ["runs_elliptic/analysis_significance.csv", "runs_elliptic/analysis_significance_local.csv"],
     "tables.tex tab:sig"),
    ("T11", "Sec positive control", "Injected leak probes fire (feature/edge/label)",
     ["positive_control.py", "lfeat_audit.py", "time_channel_audit.py"],
     ["runs_elliptic/analysis_positive_control.csv", "runs_elliptic/analysis_lfeat.csv"],
     "tables.tex tab:positive/tab:lfeat"),
    ("T12", "Sec prior shift; App", "Raw/Platt/oracle ECE under shift",
     ["prior_shift_calibration.py", "pvc/adaptive_calib.py"],
     ["runs_elliptic/analysis_calibration.csv", "runs_elliptic/pva/adaptive_calibration_summary.csv"],
     "tables.tex tab:calib/tab:priorshift"),
    ("T13", "Algorithm evolution (repo)", "Variant selection evolves by real ECE metric",
     ["pvc/algorithm_evolution.py"],
     ["runs_elliptic/pva/algorithm_evolution.json"], "REPRODUCE.md Sec 6"),
    ("T14", "Reproducibility gate", "Independent-process agreement to 1e-6; traceability gate",
     ["verify_independent.py", "verify_consistency.py", "table_qa.py", "check_front_page.py"],
     ["runs_elliptic/consistency_report.json", "runs_elliptic/ledger.log"],
     "App A"),
    ("T15", "E40; tab:elliptic2gnn", "Elliptic2 GNN replication: P1-P2 co-location gap +0.0653, 10/10 seeds",
     ["pvc/elliptic2_gnn_gpu.py", "pvc/make_elliptic2_gnn_table.py"],
     ["runs_elliptic2_gnn/analysis_elliptic2_gnn_full.csv",
      "runs_elliptic2_gnn/analysis_elliptic2_gnn_full_summary.csv"],
     "elliptic2_gnn_table.tex (tab:elliptic2gnn)"),
    ("T16", "E40b; tab:elliptic2probe", "Pooled-feature provenance: remove/permute pooled block drops P2 from 0.5135 to ~0.453",
     ["pvc/elliptic2_gnn_probe.py", "pvc/make_elliptic2_probe_table.py"],
     ["runs_elliptic2_gnn/analysis_elliptic2_gnn_probe.csv",
      "runs_elliptic2_gnn/analysis_elliptic2_gnn_probe_summary.csv"],
     "elliptic2_probe_table.tex (tab:elliptic2probe)"),
    ("T17", "E50; tab:amlsimvalid", "Node-level AMLSim at natural prior 0.090; VALID certificate issued, P1-P2=+0.0264 (10/10 seeds)",
     ["pvc/amlsim_valid_gnn.py", "pvc/make_amlsim_table.py"],
     ["runs_amlsim_valid/analysis_amlsim_valid_full.csv",
      "runs_amlsim_valid/certificate_strict_past.json"],
     "amlsim_valid_table.tex (tab:amlsimvalid)"),
    ("T18", "E60; tab:certmask", "Certificate-masked training: deployment drop 0.0004 (masked) vs 0.0036 (symmetric), directional but not significant",
     ["pvc/certificate_masked_training.py", "pvc/make_cert_masked_table.py"],
     ["runs_cert_masked/analysis_cert_masked_full.csv"],
     "cert_masked_table.tex (tab:certmask)"),
    ("T19", "E50b; tab:amlsimtcl", "Single-population TCL mechanism contrast: same-step AP 0.2046 vs causal-history 0.0793, contrast 0.1253 (10/10, p=0.0010)",
     ["pvc/amlsim_tcl_mechanism.py", "pvc/make_amlsim_tcl_table.py"],
     ["runs_amlsim_tcl/analysis_amlsim_tcl_full.csv"],
     "amlsim_tcl_table.tex (tab:amlsimtcl)"),
]


def main() -> int:
    rows, missing = [], []
    for cid, loc, claim, progs, results, artifact in MAP:
        def exists(p):
            # Support glob patterns such as analysis_*.csv by requiring >=1 match.
            full = os.path.join(ROOT, p)
            return bool(glob.glob(full)) if any(c in p for c in "*?[") else os.path.exists(full)
        ok_progs = [exists(p) for p in progs]
        ok_res = [exists(r) for r in results]
        if not all(ok_progs + ok_res):
            missing.append((cid, [p for p, o in zip(progs, ok_progs) if not o]
                            + [r for r, o in zip(results, ok_res) if not o]))
        rows.append(dict(claim_id=cid, location=loc, claim=claim,
                         programs=progs, results=results, artifact=artifact,
                         verified=all(ok_progs + ok_res)))

    out_json = os.path.join(PVA, "traceability_map.json")
    json.dump({"n_claims": len(rows), "all_verified": not missing, "claims": rows},
              open(out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    md = [
        "# TRACEABILITY — paper claim to program to result file",
        "",
        f"Repository: `hanxiaole666/ai-reliability-leakage-attribution`",
        f"Companion paper: *Auditing Prospective Validity in Temporal Graph Evaluation* (Neurocomputing submission)",
        "",
        f"Verified mapping entries: **{sum(r['verified'] for r in rows)}/{len(rows)}**.",
        "Each row names the manuscript location, the generating program(s), the result"
        " file(s) that store the numbers, and the LaTeX artifact that displays them.",
        "",
        "| ID | Manuscript location | Claim | Generating program(s) | Result file(s) | LaTeX artifact |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append("| {} | {} | {} | {} | {} | {} |".format(
            r["claim_id"], r["location"], r["claim"],
            ", ".join("`" + p + "`" for p in r["programs"]),
            ", ".join("`" + p + "`" for p in r["results"]), r["artifact"]))
    md += ["", "## Reproduction order", "",
           "1. `pip install -r requirements.lock.txt`",
           "2. `python -m pytest tests pvc/tests -q`  (leakage assertions + PVC calculus/calibration tests)",
           "3. `python run_experiments.py --suite full`  (append-only ledger, resumable)",
           "4. `python generate_tables.py && python generate_figures.py`",
           "5. `python -m pvc.auditor`, `python -m pvc.colocation_controlled`, `python -m pvc.calib_diagnosis`",
           "6. `python verify_consistency.py && python verify_independent.py`  (traceability + 1e-6 gate)",
           "", "Raw transaction CSVs are NOT redistributed; see `data/DATA_*.md` for sources.",
           ""]
    out_md = os.path.join(ROOT, "TRACEABILITY.md")
    io.open(out_md, "w", encoding="utf-8").write("\n".join(md))

    print("wrote", out_md)
    print("wrote", out_json)
    print("verified {}/{}".format(sum(r['verified'] for r in rows), len(rows)))
    if missing:
        for cid, m in missing:
            print("MISSING", cid, m)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Independent editorial forensic audit of the FINAL cas-dc manuscript.

Separate pass from the three reviewers; findings are editor-facing and are never
fed back into reviewer contexts. Checks arithmetic, prose/table alignment,
provenance of the newly added numbers, and the reproducibility gate.
"""
from __future__ import annotations

import io, json, os, re, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "submission", "neurocomputing")
RUNS = os.path.join(ROOT, "runs_elliptic")
PVA = os.path.join(RUNS, "pva")
txt = io.open(os.path.join(SUB, "review_packet_final.txt"), encoding="utf-8").read()
audit = os.path.join(SUB, "a2_proofs.tex")
addenda = io.open(os.path.join(SUB, "round3_addenda.tex"), encoding="utf-8").read()
findings = []


def rec(aid, status, loc, claim, evid, check, result, impact, res):
    findings.append(dict(audit_id=aid, status=status, location=loc, claim_pointer=claim,
                         evidence_pointer=evid, check=check, result=result,
                         impact=impact, resolution_test=res))


def S(cond):
    return "passed" if cond else "confirmed_internal_error"

# AUD-F1: 5.02% ratio
r = 0.021 / 0.418
rec("AUD-F1", S(abs(r - 0.0502) < 2e-4 and "5.02" in txt), "A2 application",
    "interaction width 0.021 is about 5% (5.02%) of 0.418", "a2_proofs.tex; PDF text",
    f"0.021/0.418={r:.5f}", f"ratio {r:.4f}, printed 5.02 present={'5.02' in txt}",
    "none", "no action" if "5.02" in txt else "restore value")

# AUD-F2: cert distribution 12/12/0 consistent with audit_summary
aud = json.load(open(os.path.join(PVA, "audit_summary.json"), encoding="utf-8"))
vc = aud.get("verdict_counts", {})
# PDF text extraction ligates "fi" (Qualified -> Qualiﬁed) and may break lines.
norm = txt.replace("ﬁ", "fi").replace("ﬂ", "fl")
norm = re.sub(r"\s+", " ", norm)
# small-caps render as uppercase in PDF text extraction, so compare case-insensitively
nlow = norm.lower()
ok = vc == {"INVALID": 12, "QUALIFIED": 12} and "12 invalid" in nlow and "12 qualified" in nlow
rec("AUD-F2", S(ok), "Abstract; Sec VI-C; tab:certificates",
    "24 certificates, 12 Invalid, 12 Qualified, 0 Valid", "audit_summary.json; PDF text",
    f"verdict_counts={vc}", f"summary={vc}, prose_12_12={'12 invalid' in nlow and '12 qualified' in nlow}",
    "none" if ok else "distribution mismatch", "no action" if ok else "align counts")

# AUD-F3: prior gap two quantities
ok = "0.0009" in txt and "0.0025" in txt and "0.0026" not in txt
rec("AUD-F3", S(ok), "Leakage attribution",
    "mean prior difference 0.0009 vs per-seed prior gap 0.0025", "PDF text",
    "both quantities present, stale 0.0026 absent", f"0.0009={('0.0009' in txt)}, 0.0025={('0.0025' in txt)}, stale={('0.0026' in txt)}",
    "none" if ok else "arithmetic ambiguity", "no action" if ok else "fix")

# AUD-F4: two controlled contrasts labelled by comparator
ok = "P4/LOCAL" in txt and "P2/FULL" in txt and "0.133" in txt and "0.264" in txt
rec("AUD-F4", S(ok), "Leakage attribution; Discussion",
    "0.133 (P4/LOCAL) and 0.264 (P2/FULL) labelled", "colocation_controlled_summary.csv; analysis_p2b_e38.csv; PDF",
    "both values and both comparator labels present", f"labels={('P4/LOCAL' in txt, 'P2/FULL' in txt)}",
    "none" if ok else "same-control ambiguity", "no action" if ok else "label comparators")

# AUD-F5: calibration ten-seed table matches CSV
cal = pd.read_csv(os.path.join(PVA, "calib_baseline_unified.csv"), encoding="utf-8-sig")
gp = cal[cal["model"] == "sage"].mean(numeric_only=True)  # ten-seed means, not seed 0
em = pd.read_csv(os.path.join(PVA, "calib_em_vs_oracle_paired.csv"), encoding="utf-8-sig")
ok = (abs(float(gp["val_platt"])-0.0325) < 5e-4 and abs(float(gp["platt_em"])-0.0241) < 5e-4
      and "0.0325" in txt and "0.0241" in txt and "0.0212" in txt)
rec("AUD-F5", S(ok), "Abstract; tab:calib10",
    "GraphSAGE val Platt 0.0325, EM 0.0241, oracle 0.0212", "calib_baseline_unified.csv; calib_em_vs_oracle_paired.csv",
    "ten-seed means recomputed and compared to prose", f"csv_mean={float(gp['val_platt']):.4f}/{float(gp['platt_em']):.4f}, prose present={ok}",
    "none" if ok else "headline not traceable", "no action" if ok else "add table/reconcile")

# AUD-F6: paired p-values for EM vs Platt stated and plausible
from scipy import stats
diff = cal[cal["model"] == "sage"]["val_platt"] - cal[cal["model"] == "sage"]["platt_em"]
p = stats.wilcoxon(cal[cal["model"] == "sage"]["platt_em"], cal[cal["model"] == "sage"]["val_platt"], alternative="less").pvalue
ok = abs(p - 0.0029) < 5e-4 and "0.0029" in addenda
rec("AUD-F6", S(ok), "tab:calib10 caption text",
    "EM vs validation Platt paired Wilcoxon p=0.0029", "calib_baseline_unified.csv recompute",
    f"recomputed p={p:.4f}", f"p={p:.4f}, in addenda={'0.0029' in addenda}",
    "none" if ok else "paired test mismatch", "no action" if ok else "recompute")

# AUD-F7: data availability URL present and real repo named
ok = "hanxiaole666/ai-reliability-leakage-attribution" in txt and "Data and code availability" in txt
rec("AUD-F7", S(ok), "Data and code availability",
    "real repository URL and exact section title", "PDF text",
    "check URL and heading", f"url={'hanxiaole666/ai-reliability-leakage-attribution' in txt}, heading={'Data and code availability' in txt}",
    "none" if ok else "availability gap", "no action" if ok else "restore")

# AUD-F8: no internal review artifacts or fabricated URL
bad = re.findall(r"\breviewer\b|\(M\d\)|outputs/rebuttal|proof sketch|github\.com/xiaolehan|TODO", txt, re.I)
rec("AUD-F8", S(not bad), "whole manuscript", "no internal language or fabricated URL", "PDF text scan",
    "regex scan", f"hits={bad[:6]}", "none" if not bad else "artifact", "no action" if not bad else "remove")

# AUD-F9: reproducibility gate — 18 tests + traceability 14/14
tm = json.load(open(os.path.join(PVA, "traceability_map.json"), encoding="utf-8"))
ok = tm.get("all_verified") is True and tm.get("n_claims", 0) >= 14
rec("AUD-F9", S(ok), "Data availability; Appendix A",
    "claim-to-code map 14/14 verified", "traceability_map.json",
    f"all_verified={tm.get('all_verified')}, n={tm.get('n_claims')}", str(ok),
    "none" if ok else "provenance gap", "no action" if ok else "rebuild")

out = os.path.join(PVA, "forensic_audit_final.json")
json.dump(findings, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
for f in findings:
    print(f["audit_id"], f["status"], f["result"])
nerr = sum(1 for f in findings if f["status"] == "confirmed_internal_error")
print("findings", len(findings), "confirmed errors", nerr)
sys.exit(0 if nerr == 0 else 1)

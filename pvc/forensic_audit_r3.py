# -*- coding: utf-8 -*-
"""Editor-facing forensic audit, round 3. Independent of the three reviewers.

Focus: the newly added E40 experiment and the consistency of the manuscript
after replacing the old 'no GNN on Elliptic2' claim. Findings go to the editor
only and are never fed back into reviewer contexts.
"""
from __future__ import annotations

import io, json, os, re, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "submission", "neurocomputing")
txt = io.open(os.path.join(SUB, "review_packet_final.txt"), encoding="utf-8").read()
norm = re.sub(r"\s+", " ", txt.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff"))
E40 = os.path.join(ROOT, "runs_elliptic2_gnn")
findings = []


def rec(aid, ok, claim, evid, check, result, impact):
    findings.append(dict(audit_id=aid, status="passed" if ok else "confirmed_internal_error",
                         claim_pointer=claim, evidence_pointer=evid, check=check,
                         result=result, impact="none" if ok else impact))


def S(c):
    return "passed" if c else "confirmed_internal_error"

# F1: E40 headline numbers match CSV
d = pd.read_csv(os.path.join(E40, "analysis_elliptic2_gnn_full.csv"))
p = d.pivot(index="seed", columns="protocol", values="pr_auc")
g12 = float((p.P1 - p.P2).mean()); g14 = float((p.P1 - p.P4).mean())
g34 = float((p.P3 - p.P4).mean()); g23 = float((p.P2 - p.P3).mean())
ok = (abs(g12-0.0653)<5e-4 and abs(g14-0.1275)<5e-4 and
      abs(g34-0.0444)<5e-4 and abs(g23-0.0178)<5e-4)
rec("F3-1", ok, "E40 gaps 0.0653/0.1275/0.0444/0.0178", "analysis_elliptic2_gnn_full.csv",
    "recompute 10-seed paired means", f"{g12:.4f}/{g14:.4f}/{g34:.4f}/{g23:.4f}",
    "headline arithmetic wrong")

# F2: seed counts 10/10 and 9/10 coherent
ok = (int((p.P1>p.P2).sum())==10 and int((p.P1>p.P4).sum())==10 and
      int((p.P3>p.P4).sum())==9 and int((p.P2>p.P3).sum())==6)
rec("F3-2", ok, "positive-in-seeds counts 10/10,9/10,6/10", "E40 CSV",
    "count positive paired differences",
    f"{int((p.P1>p.P2).sum())}/{int((p.P1>p.P4).sum())}/{int((p.P3>p.P4).sum())}/{int((p.P2>p.P3).sum())}",
    "seed-count claim wrong")

# F3: device is CUDA and n/prior match prose
ok = set(d.device.unique())=={"cuda"} and int(d.n_components.median())==5526 and abs(d.prior.mean()-0.462)<1e-3
rec("F3-3", ok, "E40 GPU device, n=5526, prior~0.462", "E40 CSV",
    "device/n/prior recompute", f"{d.device.unique()}/{d.n_components.median()}/{d.prior.mean():.4f}",
    "method description wrong")

# F4: stale 'no graph model trained on Elliptic2' gone everywhere in packet; E40 present
ok = ("no graph model is trained on Elliptic2" not in norm.lower() and
      "Elliptic2 neural replication" in txt and "0.0653" in txt)
rec("F3-4", ok, "no stale no-GNN claim; E40 present", "PDF text",
    "normalized substring check", f"stale={'no graph model is trained' in norm.lower()}, E40={'0.0653' in txt}",
    "section-level contradiction")

# F5: abstract interval language retained
ok = ("rather than prior shift or same-period context" in norm or "consistent with dominating" in norm) and ("not identity attribution or legal admissibility" in norm or "point attribution is not licensed" in norm)
rec("F3-5", ok, "abstract identification-boundary language", "PDF text",
    "three-phrase check", str(ok), "identification discipline lost")

# F6: E40 table is in the packet and captioned with case-control + prior
# The \label{tab:elliptic2gnn} renders as a table number in PDF text extraction,
# so check the caption wording instead of the literal label.
ok = "case-control" in norm and "0.462" in txt and "Elliptic2 neural replication of the protocol effect" in norm
rec("F3-6", ok, "E40 table states case-control and prior", "PDF text",
    "caption transparency check", str(ok), "design not disclosed")

# F7: no internal build language / defensive asides
# Only flag build-language table captions ("Generated from certificates.csv.") and
# first-person review asides. Legitimate provenance prose such as "regenerated from
# the released result CSVs" and the released-file list "(pva/certificates.csv," is OK.
bad = re.findall(r"Generated from \\\\texttt|Table XXIV|not a suspicious duplicate|by mistake|pre-registered primary|github\.com/xiaolehan", norm, re.I)
rec("F3-7", not bad, "no internal/defensive language", "PDF text",
    "regex scan", f"hits={bad[:6]}", "artifact in manuscript")

# F8: references complete (Daubert) and no dup identifiers
bib = io.open(os.path.join(SUB, "references.bib"), encoding="utf-8").read()
ok = "113 S. Ct. 2786" in bib and "author" in bib.split("daubert1993")[1][:300] and "arXiv:2006.04131" not in bib
rec("F3-8", ok, "reference metadata clean", "references.bib",
    "Daubert complete + no dup notes", str(ok), "reference check failure")

# F9: traceability 15/15 and all programs/results exist
tm = json.load(open(os.path.join(ROOT, "runs_elliptic", "pva", "traceability_map.json"), encoding="utf-8"))
ok = tm.get("all_verified") is True and tm.get("n_claims", 0)>=15
rec("F3-9", ok, "traceability map 15/15 incl E40", "traceability_map.json",
    "all_verified and count", f"{tm.get('all_verified')}/{tm.get('n_claims')}", "provenance gap")

# F10: E50 VALID certificate reachable and numbers coherent
import json as _j
e50 = os.path.join(ROOT, "runs_amlsim_valid")
cer = _j.load(open(os.path.join(e50, "certificate_strict_past.json"), encoding="utf-8"))
d50 = pd.read_csv(os.path.join(e50, "analysis_amlsim_valid_full.csv"))
pv = d50.pivot(index="seed", columns="arm", values="pr_auc")
gap = float((pv.P1 - pv.P2).mean()); npos = int((pv.P1 > pv.P2).sum())
# Review-driven honest framing: VALID reachable, but E50 makes NO detection claim;
# the prior confound and lift non-significance must be stated, and the old
# overclaim ("costs no measurable accuracy" / "inflates PR-AUC by 0.0264") must be gone.
ok = (cer["certificate"]["verdict"] == "VALID" and cer["certificate"]["strictly_valid"] is True
      and cer["future_after_filter"] == 0 and abs(gap - 0.0264) < 5e-4 and npos == 10
      and "0.0264" in txt and "lift" in norm and "no detection" in norm.lower()
      and "costs no measurable accuracy" not in norm and "0.0242" in txt)
rec("F3-10", ok, "E50 VALID reachable + confound honestly framed (lift, no detection claim)", "runs_amlsim_valid/*",
    "certificate status + confound/lift language + no legacy overclaim",
    f"verdict={cer['certificate']['verdict']} strict={cer['certificate']['strictly_valid']} gap={gap:.4f} pos={npos} lift={'lift' in norm} honest={'no detection' in norm.lower()}",
    "E50 overclaimed or confound hidden")

# F11: E60 certificate-masked training honest null result
e60 = os.path.join(ROOT, "runs_cert_masked")
d60 = pd.read_csv(os.path.join(e60, "analysis_cert_masked_full.csv"))
q = d60.pivot_table(index="seed", columns=["train_edge", "eval_edge"], values="pr_auc")
d_sym = (q[("sym", "strict")] - q[("sym", "sym")]).mean()
d_cert = (q[("strict", "strict")] - q[("strict", "sym")]).mean()
ok = (abs(d_sym - (-0.0036)) < 1e-3 and abs(d_cert - (-0.0004)) < 1e-3
      and "not significant" in norm and "0.976" in txt and "masked-trained" in norm)
rec("F3-11", ok, "E60 masked-training null reported honestly", "runs_cert_masked/*",
    "recompute deployment drops + null language in prose",
    f"sym_drop={d_sym:.4f} cert_drop={d_cert:.4f} honest={'not significant' in txt}",
    "E60 effect misrepresented")

# F12: every BibTeX key is covered by the reference verification report
import re as _re
bib = io.open(os.path.join(SUB, "references.bib"), encoding="utf-8").read()
rv_paths = [os.path.join(ROOT, "submission", "REFERENCES_VERIFIED.md"),
            os.path.join(SUB, "REFERENCES_VERIFIED.md")]
rv = ""
for rp in rv_paths:
    if os.path.exists(rp):
        rv = io.open(rp, encoding="utf-8").read(); break
keys = set(_re.findall(r"@\w+\{([^,]+),", bib))
uncovered = sorted(k for k in keys if k not in rv)
ok = (len(uncovered) == 0 and "All 39 entries" in rv)
rec("F3-12", ok, "all BibTeX keys covered by verification report", "references.bib + REFERENCES_VERIFIED.md",
    "literal key coverage + count claim", f"keys={len(keys)} uncovered={uncovered}",
    "unverified reference in manuscript")

# F13: VALID claim scoped consistently (zero-VALID for released real graphs; P4v auxiliary on simulator)
ok = ("released real-graph target" in norm and "auxiliary" in norm.lower()
      and "no released real-graph target" in norm
      and "second real-graph node-level" not in norm)
rec("F3-13", ok, "VALID attainability scoped: real graphs zero, P4v auxiliary simulator", "PDF text",
    "scope-consistency check", f"scoped={'no released real-graph target' in norm}, no_mislabel={'second real-graph node-level' not in norm}",
    "VALID contradiction or simulator mislabeled as real graph")

# F14: E50b single-population mechanism contrast coherent
e50b = os.path.join(ROOT, "runs_amlsim_tcl")
d50b = pd.read_csv(os.path.join(e50b, "analysis_amlsim_tcl_full.csv"))
ct = d50b.contrast
cm = float(d50b.contrast_count_matched.mean())
ok = (abs(ct.mean() - 0.1042) < 5e-3 and abs(cm - 0.0200) < 5e-3
      and "0.1042" in txt and "0.0200" in txt and "count-matched contrast" in norm
      and "within-graph" in norm)
rec("F3-14", ok, "E50b within-graph count-matched contrast (0.0200 vs 0.1042 unmatched)", "runs_amlsim_tcl/*",
    "recompute both contrasts + honest framing in prose",
    f"unmatched={ct.mean():.4f} count_matched={cm:.4f} within_graph={'within-graph' in norm}",
    "E50b count-matched confound hidden or numbers wrong")

# F15: report-level review fixes (six edits) all landed, no legacy claims remain
ok = ("0.0042" in txt and "94%" in norm and "5.02" not in txt
      and "0.257" in txt and "single seed (seed 0)" in norm
      and "0.0212" in txt and "within-graph" in norm
      and "count-matched contrast" in norm and "Strict = Y" in norm
      and "divided by each arm" not in norm)
rec("F3-15", ok, "six report-level fixes present, legacy claims absent", "PDF text",
    "cross-check all six edits", f"delta_excess={'0.0042' in txt} no_5.02={'5.02' not in txt} within_graph={'within-graph' in norm} strictY={'Strict = Y' in norm}",
    "a report fix or scope correction was not applied")

# F16: v42 review seven items landed (dual-population, rel-total, 94%, sign-only, seed, CI, refs)
ok = ("different populations" in norm.replace("ﬀ", "ff")
      and "19%" in txt and ("about 94% of which is" in norm or "95% of the inflation" in norm) and "93% of which" not in norm
      and "not distinguishable from zero" in norm and "reduced magnitude" not in norm
      and "one-sided lower bound" in norm and "0.0636" in txt
      and "width is undefined" in norm and "mechanistic evidence" in norm)
rec("F3-16", ok, "v42 seven report fixes present (dual pop / 94% / sign-only / seed / CI)", "PDF text",
    "cross-check all seven v42 edits",
    f"dualpop={'different populations' in norm} 94pct={'94%' in txt} signonly={'not distinguishable from zero' in norm} lowerbound={'one-sided lower bound' in norm}",
    "a v42 report fix was not applied")

# F17: v43 Minor items -- table prefix fix, rel TCL label, prevalence typo, paired test
import re as _r
tab_n = len(_r.findall(r"\bTable [0-9]", txt))
ok = (tab_n >= 90 and "Table 15 and Fig. 4" in txt and "reported in 3" not in txt
      and "rel TCL column" in norm and "natural-prevalence" in norm
      and "0.0785" in txt and "paired bootstrap" in norm)
rec("F3-17", ok, "v43 cross-ref root fix (Table prefix) + rel TCL label + typo + paired test", "PDF text",
    "Table-prefix count + legacy bare refs absent + paired CI present",
    f"table_N={tab_n} relTCL={'rel TCL column' in norm} paired={'0.0785' in txt}",
    "cross-reference or label fix regressed")

# F18: appendices precede bibliography; submission declarations present
app_c = "_appendix"  # locate Exploratory Two-Seed Controls heading before References
ipos = txt.find("Exploratory Two-Seed")
rpos = min([x for x in [txt.find("References"), txt.find("REFERENCES")] if x >= 0] or [len(txt)])
ok = (0 <= ipos < rpos and "Competing interests" in norm
      and "CRediT" in norm and "Data and code availability" in norm
      and "release v1.23" in norm and "SHA256" in norm)
rec("F3-18", ok, "appendix C before references; declarations + data/code statement present", "PDF text",
    "structural order + required declarations",
    f"appendix_C_at={ipos} refs_at={rpos} order_ok={ipos<rpos} credit={'CRediT' in norm}",
    "appendix after references or a required declaration missing")

out = os.path.join(E40, "forensic_audit_r3.json")
json.dump(findings, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
for f in findings:
    print(f["audit_id"], f["status"], f["result"])
nerr = sum(1 for f in findings if f["status"]=="confirmed_internal_error")
print("findings", len(findings), "confirmed errors", nerr)
sys.exit(0 if nerr==0 else 1)

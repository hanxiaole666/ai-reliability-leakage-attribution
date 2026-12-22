# -*- coding: utf-8 -*-
"""Forensic consistency audit for TIFS v3 (editorial pass, separate from reviewers).

Checks arithmetic identities, headline-number traceability, prose/table alignment
and reproducibility gate. Emits structured findings per forensic-consistency-audit.md.
"""
from __future__ import annotations

import io, json, os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUB = os.path.join(ROOT, "submission", "tifs_v3")
RUNS = os.path.join(ROOT, "runs_elliptic")
tex = io.open(os.path.join(SUB, "main.tex"), encoding="utf-8").read()
findings = []


def rec(aid, status, loc, claim, evid, check, result, impact, res, overlap="none identified"):
    findings.append(dict(audit_id=aid, status=status, location=loc, claim_pointer=claim,
                         evidence_pointer=evid, check=check, result=result, impact=impact,
                         resolution_test=res, reviewer_overlap=overlap))


def has(s):
    return s in tex


# AUD-01: 0.021/0.418 = 5.02%, "about 5%" claim
r = 0.021 / 0.418
proofs_tex = io.open(os.path.join(SUB, "a2_proofs.tex"), encoding="utf-8").read()
if abs(r - 0.0502) < 0.0002 and "5.02\\%" in proofs_tex and "about $5\\%" in proofs_tex:
    rec("AUD-01", "passed", "A2 proofs; Prop3 application",
        "interaction width 0.021 is about 5% (5.02%) of total 0.418",
        "a2_proofs.tex four-channel paragraph", f"0.021/0.418={r:.5f}",
        "5.02% matches; wording is 'about 5%', not 'below 5%'", "none", "no action")
else:
    has502 = has("5.02" + chr(92) + "%")
    rec("AUD-01", "confirmed_internal_error", "A2 proofs",
        "interaction width relative claim", "a2_proofs.tex", "recompute ratio and wording",
        "ratio={}, has5.02={}".format(r, has502), "claim may be imprecise", "restore 5.02% wording")

# AUD-02: split interval endpoints trace to CSV
fixed = pd.read_csv(os.path.join(RUNS, "analysis_fixed_view.csv"), encoding="utf-8-sig")
sel = fixed[(fixed["graph"] == "Elliptic") & (fixed["model"] == "GraphSAGE")]
lo = float(sel["tcl_delta"].iloc[0]); hi = float(sel["delta"].iloc[0])
if abs(lo - 0.397) < 2e-3 and abs(hi - 0.418) < 2e-3:
    rec("AUD-02", "passed", "A2 Prop2 application; worked example",
        "split effect interval [0.397, 0.418]", "analysis_fixed_view.csv Elliptic GraphSAGE",
        f"min={lo}, max={hi}", "both endpoints match CSV", "none", "no action")
else:
    rec("AUD-02", "confirmed_internal_error", "A2 interval",
        "split interval", "CSV", "recompute", f"{lo}/{hi}", "numeric mismatch", "fix endpoints")

# AUD-03: co-location controlled numbers trace to summary CSV
co = pd.read_csv(os.path.join(RUNS, "pva", "colocation_controlled_summary.csv"), encoding="utf-8-sig")
sage = co[co["model"] == "sage"].iloc[0]
d = float(sage["co_location_delta_mean"]); sd = float(sage["co_location_delta_sd"])
p4p = float(sage["p4_window_prior"]); p2p = float(sage["p2b_window_prior"])
ok = abs(d - 0.133) < 2e-3 and abs(sd - 0.037) < 2e-3 and abs(p4p - 0.0631) < 2e-3 and abs(p2p - 0.0622) < 2e-3
rec("AUD-03", "passed" if ok else "confirmed_internal_error", "Leakage attribution",
    "controlled co-location 0.133+/-0.037, priors 0.0631 vs 0.0622",
    "pva/colocation_controlled_summary.csv", f"delta={d:.4f} sd={sd:.4f} priors={p4p:.4f}/{p2p:.4f}",
    "match" if ok else "MISMATCH", "none" if ok else "claim numeric mismatch",
    "no action" if ok else "correct numbers")

# AUD-04: EM vs oracle sign test p and bin sensitivity
cd = pd.read_csv(os.path.join(RUNS, "pva", "calib_em_vs_oracle_paired.csv"), encoding="utf-8-sig")
pset = set(round(float(v), 3) for v in cd["sign_p"])
ok = pset == {0.109}
rec("AUD-04", "passed" if ok else "provenance_gap", "Calibration",
    "EM indistinguishable from oracle p=0.109", "pva/calib_em_vs_oracle_paired.csv",
    f"sign_p values={sorted(pset)}", "match" if ok else "p value differs",
    "none" if ok else "recheck claim", "no action" if ok else "align p")

# AUD-05: certificate count and distribution
aud = json.load(open(os.path.join(RUNS, "pva", "audit_summary.json"), encoding="utf-8"))
n = aud.get("n_certificates")
rec("AUD-05", "passed" if n == 24 else "confirmed_internal_error", "A3 auditor",
    "24 certificates", "pva/audit_summary.json", f"n_certificates={n}",
    "match" if n == 24 else "MISMATCH", "none" if n == 24 else "count mismatch",
    "no action" if n == 24 else "fix count")

# AUD-06: raw ECE two definitions labelled
ok = has("0.2203") and has("0.1751") and "labelled with its evaluation split" in tex
rec("AUD-06", "passed" if ok else "provenance_gap", "Calibration",
    "raw ECE 0.2203 test vs 0.1751 validation", "main.tex calibration paragraph",
    "check both values and split labels present", "match" if ok else "missing",
    "none" if ok else "definition still unlabelled", "no action" if ok else "label splits")

# AUD-07: no stray internal language / reviewer artifacts
bad = re.findall(r"\breviewer\b|\(M\d\)|H1_|proof sketch|to be filled|TODO", tex, re.I)
rec("AUD-07", "passed" if not bad else "confirmed_internal_error", "whole manuscript",
    "no internal review artifacts", "main.tex scan", f"hits={bad[:5]}",
    "clean" if not bad else "artifacts found", "none" if not bad else "presentation defect",
    "no action" if not bad else "remove artifacts")

# AUD-08: abstract numeric anchors count
m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
nums = re.findall(r"0\.\d+", m.group(1)) if m else []
ok = 1 <= len(nums) <= 4
rec("AUD-08", "passed" if ok else "provenance_gap", "Abstract",
    "abstract carries 1-4 numeric anchors", "abstract", f"anchors={nums}",
    "ok" if ok else "too many/none", "none" if ok else "readability issue",
    "no action" if ok else "adjust anchors")

out = os.path.join(RUNS, "pva", "forensic_audit_v3.json")
json.dump(findings, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
for f in findings:
    print(f["audit_id"], f["status"], f["result"])
print("findings:", len(findings), "confirmed errors:",
      sum(1 for f in findings if f["status"] == "confirmed_internal_error"))
sys.exit(0 if all(f["status"] in ("passed",) for f in findings) else 1)

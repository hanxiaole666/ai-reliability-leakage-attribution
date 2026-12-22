# -*- coding: utf-8 -*-
"""Assemble the public GitHub release directory from verified local assets.

Rule: ship programs + analysis results + test logs + docs, NOT raw transaction
CSVs and NOT the 1000+ per-seed JSON blobs (their aggregates live in the CSVs).
Everything copied here is traceable via TRACEABILITY.md.
"""
from __future__ import annotations

import glob, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ccfa_pipeline
PROJ = os.path.dirname(ROOT)
GOLD = os.path.join(ROOT, "github_upload", "ai-reliability-leakage-attribution_v1.11_github_upload")
REL = os.path.join(PROJ, "EM_upload", "github_release")

copy_log = []
def cp(src, dst):
    if os.path.isdir(src):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        copy_log.append(("DIR", os.path.relpath(src, PROJ)))
    elif os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        copy_log.append(("FILE", os.path.relpath(src, PROJ)))
    else:
        copy_log.append(("MISS", os.path.relpath(src, PROJ)))

os.makedirs(REL, exist_ok=True)

# 1. Core pipeline programs (top level .py) - current versions with PVC additions.
for py in sorted(glob.glob(os.path.join(ROOT, "*.py"))):
    cp(py, os.path.join(REL, "src", os.path.basename(py)) if os.path.basename(py) in
       ("run_experiments.py",) else os.path.join(REL, os.path.basename(py)))
# run_experiments.py belongs in root in the original layout; fix by moving copy back
p = os.path.join(REL, "src", "run_experiments.py")
if os.path.exists(p):
    shutil.move(p, os.path.join(REL, "run_experiments.py"))

# 2. PVC module (the A1/A2/A3 + calibration + controlled contrasts + audits).
cp(os.path.join(ROOT, "pvc"), os.path.join(REL, "pvc"))

# 3. Traced doc artifacts generated this round.
for f in ("TRACEABILITY.md", "EXPERIENCE_LIBRARY.md"):
    cp(os.path.join(ROOT, f), os.path.join(REL, f))
# Reference-list verification record (all 39 bib entries checked against authoritative sources).
cp(os.path.join(ROOT, "submission", "REFERENCES_VERIFIED.md"),
   os.path.join(REL, "REFERENCES_VERIFIED.md"))
cp(os.path.join(ROOT, "runs_elliptic", "pva", "traceability_map.json"),
   os.path.join(REL, "results", "pva", "traceability_map.json"))

# 4. Analysis result CSVs from runs_elliptic (aggregates only, no seed JSON, no raw data).
for csv in sorted(glob.glob(os.path.join(ROOT, "runs_elliptic", "analysis_*.csv"))):
    cp(csv, os.path.join(REL, "results", os.path.basename(csv)))
for f in ("summary.csv", "data_audit.json", "consistency_report.json"):
    cp(os.path.join(ROOT, "runs_elliptic", f), os.path.join(REL, "results", f))

# 5. PVA result directory (certificates, calibration, co-location, audits, worked example).
for f in sorted(os.listdir(os.path.join(ROOT, "runs_elliptic", "pva"))):
    if f.endswith((".csv", ".json")):
        cp(os.path.join(ROOT, "runs_elliptic", "pva", f),
           os.path.join(REL, "results", "pva", f))

# 5b. E40 Elliptic2 GNN replication results (GPU run).
e40 = os.path.join(ROOT, "runs_elliptic2_gnn")
for f in sorted(os.listdir(e40)):
    if f.endswith((".csv", ".json")):
        cp(os.path.join(e40, f), os.path.join(REL, "results", "elliptic2_gnn", f))

# 5c. E50 AMLSim VALID-protocol node-level results.
e50 = os.path.join(ROOT, "runs_amlsim_valid")
for f in sorted(os.listdir(e50)):
    if f.endswith((".csv", ".json")):
        cp(os.path.join(e50, f), os.path.join(REL, "results", "amlsim_valid", f))

# 5d. E60 certificate-masked training results.
e60 = os.path.join(ROOT, "runs_cert_masked")
for f in sorted(os.listdir(e60)):
    if f.endswith((".csv", ".json")):
        cp(os.path.join(e60, f), os.path.join(REL, "results", "cert_masked", f))

# 5e. E50b co-location mechanism contrast results.
e50b = os.path.join(ROOT, "runs_amlsim_tcl")
for f in sorted(os.listdir(e50b)):
    if f.endswith((".csv", ".json")):
        cp(os.path.join(e50b, f), os.path.join(REL, "results", "amlsim_tcl", f))

# 6. Test suite: original tests + PVC tests.
cp(os.path.join(GOLD, "tests"), os.path.join(REL, "tests"))
cp(os.path.join(ROOT, "pvc", "tests"), os.path.join(REL, "tests", "pvc_tests"))

# 7. Config, data docs, pinned requirements (no raw CSVs).
cp(os.path.join(GOLD, "configs"), os.path.join(REL, "configs"))
for f in ("DATA_AMLSIM.md", "DATA_ELLIPTIC2.md", "manifest.json"):
    cp(os.path.join(GOLD, "data", f), os.path.join(REL, "data", f))

# 8. Run/test logs: all top-level .log files from the old upload package.
log_count = 0
for lg in sorted(glob.glob(os.path.join(GOLD, "*.log"))):
    cp(lg, os.path.join(REL, "logs", os.path.basename(lg)))
    log_count += 1

misses = [r for k, r in copy_log if k == "MISS"]
print("assembled", REL)
print("copied items:", len(copy_log), "logs:", log_count, "missing:", len(misses))
for m in misses:
    print("  MISS", m)

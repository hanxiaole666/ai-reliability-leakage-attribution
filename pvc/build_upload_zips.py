# -*- coding: utf-8 -*-
"""Build the two hand-upload archives in EM_upload.

1. Neurocomputing-LaTeX_source_full.zip  -> Elsevier submission system (source only).
2. github_source_and_logs.zip            -> GitHub manual upload (programs + results + logs).

Both archives are built from explicit file lists so they are reproducible and auditable.
"""
from __future__ import annotations

import hashlib, os, zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EM = os.path.join(PROJ, "EM_upload")
SUB = os.path.join(PROJ, "ccfa_pipeline", "submission", "neurocomputing")
GITHUB = os.path.join(EM, "github_release")

# ---- Archive 1: LaTeX source for the journal --------------------------------
LATEX_FILES = [
    ("main.tex", "main.tex"),
    ("cas-dc.cls", "cas-dc.cls"),
    ("cas-common.sty", "cas-common.sty"),
    ("cas-model2-names.bst", "cas-model2-names.bst"),
    ("references.bib", "references.bib"),
    ("tables.tex", "tables.tex"),
    ("tables_appendix.tex", "tables_appendix.tex"),
    ("a2_proofs.tex", "a2_proofs.tex"),
    ("algorithm1.tex", "algorithm1.tex"),
    ("cert_table.tex", "cert_table.tex"),
    ("round3_addenda.tex", "round3_addenda.tex"),
    ("elliptic2_gnn_table.tex", "elliptic2_gnn_table.tex"),
    ("elliptic2_probe_table.tex", "elliptic2_probe_table.tex"),
    ("amlsim_valid_table.tex", "amlsim_valid_table.tex"),
    ("cert_masked_table.tex", "cert_masked_table.tex"),
    ("amlsim_tcl_table.tex", "amlsim_tcl_table.tex"),
    ("highlights.txt", "highlights.txt"),
    ("main.pdf", "main.pdf"),
    ("figures/leakage.pdf", "figures/leakage.pdf"),
    ("figures/timestep_pr.pdf", "figures/timestep_pr.pdf"),
    ("figures/convergence.pdf", "figures/convergence.pdf"),
    ("figures/calibration.pdf", "figures/calibration.pdf"),
    ("figures/reliability.pdf", "figures/reliability.pdf"),
]

# ---- Archive 2: GitHub source + tests + logs --------------------------------
def add_tree(zf, root, prefix, rel):
    full = os.path.join(root, rel)
    if os.path.isdir(full):
        for dp, dns, fns in os.walk(full):
            dns.sort(); fns.sort()
            for fn in fns:
                f = os.path.join(dp, fn)
                arc = os.path.join(prefix, os.path.relpath(f, root))
                zf.write(f, arc)
    elif os.path.exists(full):
        zf.write(full, os.path.join(prefix, rel))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(EM, exist_ok=True)
    z1 = os.path.join(EM, "Neurocomputing-LaTeX_source_full.zip")
    missing = []
    with zipfile.ZipFile(z1, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in LATEX_FILES:
            full = os.path.join(SUB, src)
            if os.path.exists(full):
                zf.write(full, arc)
            else:
                missing.append(src)
        # Provenance manifest inside the source archive helps the editor.
        man = os.path.join(EM, "LATEX_UPLOAD_MANIFEST.md")
        if os.path.exists(man):
            zf.write(man, "UPLOAD_MANIFEST.md")
    print("wrote", z1, "files", len(LATEX_FILES) - len(missing), "missing", missing)

    z2 = os.path.join(EM, "github_source_and_logs.zip")
    n2 = 0
    with zipfile.ZipFile(z2, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(os.listdir(GITHUB)):
            add_tree(zf, GITHUB, "ai-reliability-leakage-attribution", item)
            n2 += 1
    print("wrote", z2, "top-level items", n2)

    for z in (z1, z2):
        with zipfile.ZipFile(z) as zf:
            bad = zf.testzip()
        print(os.path.basename(z), "size", os.path.getsize(z),
              "sha256", sha256(z)[:16], "crc_ok", bad is None)


if __name__ == "__main__":
    main()

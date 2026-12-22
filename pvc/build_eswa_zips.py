# -*- coding: utf-8 -*-
"""Build the two ESWA hand-upload archives in EM_upload.

1. Expert Systems with Applications-LaTeX_source_full.zip -> Elsevier system.
2. eswa_github_source_and_logs.zip -> GitHub manual upload (programs + results + logs).

Both built from explicit file lists for reproducibility and auditability.
"""
from __future__ import annotations
import hashlib, os, zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EM = os.path.join(PROJ, "EM_upload")
SUB = os.path.join(PROJ, "ccfa_pipeline", "submission", "neurocomputing")
ESWA = os.path.join(EM, "eswa_submission")
GITHUB = os.path.join(EM, "github_release")

LATEX_FILES = [
    ("main.tex", "main.tex"),
    ("cas-dc.cls", "cas-dc.cls"),
    ("cas-common.sty", "cas-common.sty"),
    ("cas-model2-names.bst", "cas-model2-names.bst"),
    ("references.bib", "references.bib"),
    ("pvc_system.tex", "pvc_system.tex"),
    ("algorithm1.tex", "algorithm1.tex"),
    ("a2_proofs.tex", "a2_proofs.tex"),
    ("cert_table.tex", "cert_table.tex"),
    ("tables.tex", "tables.tex"),
    ("tables_appendix.tex", "tables_appendix.tex"),
    ("round3_addenda.tex", "round3_addenda.tex"),
    ("elliptic2_gnn_table.tex", "elliptic2_gnn_table.tex"),
    ("elliptic2_probe_table.tex", "elliptic2_probe_table.tex"),
    ("amlsim_valid_table.tex", "amlsim_valid_table.tex"),
    ("amlsim_tcl_table.tex", "amlsim_tcl_table.tex"),
    ("cert_masked_table.tex", "cert_masked_table.tex"),
]


def add_tree(zf, root, prefix, rel):
    full = os.path.join(root, rel)
    if os.path.isdir(full):
        for dp, dns, fns in os.walk(full):
            dns.sort(); fns.sort()
            for fn in fns:
                f = os.path.join(dp, fn)
                zf.write(f, os.path.join(prefix, os.path.relpath(f, root)))
    elif os.path.exists(full):
        zf.write(full, os.path.join(prefix, rel))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    os.makedirs(EM, exist_ok=True)
    z1 = os.path.join(EM, "Expert Systems with Applications-LaTeX_source_full.zip")
    missing = []
    with zipfile.ZipFile(z1, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in LATEX_FILES:
            full = os.path.join(SUB, src)
            if os.path.exists(full):
                zf.write(full, arc)
            else:
                missing.append(src)
        for fig in ["leakage.pdf", "timestep_pr.pdf", "convergence.pdf",
                    "calibration.pdf", "reliability.pdf"]:
            zf.write(os.path.join(SUB, "figures", fig), os.path.join("figures", fig))
        zf.write(os.path.join(SUB, "main.pdf"), "main.pdf")
        for f in ["Highlights_and_Novelty.txt", "graphical_abstract.pdf",
                  "graphical_abstract.png", "UPLOAD_DESCRIPTIONS.md"]:
            zf.write(os.path.join(ESWA, f), f)
        zf.write(os.path.join(ESWA, "UPLOAD_MANIFEST.md"), "UPLOAD_MANIFEST.md")
    print("wrote", z1, "missing", missing)

    z2 = os.path.join(EM, "eswa_github_source_and_logs.zip")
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

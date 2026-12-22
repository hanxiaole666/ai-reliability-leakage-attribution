# -*- coding: utf-8 -*-
"""Build the ESWA double-anonymized upload kit: the five requested files + anonymous source."""
from __future__ import annotations
import hashlib, os, zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EM = os.path.join(PROJ, "EM_upload")
SUB = os.path.join(EM, "eswa_submission")
ANON = os.path.join(SUB, "anonymous")

FORM_FILES = [
    "Title_Page.tex",
    "Title_Page.pdf",
    "Highlights.docx",
    "Declaration_of_Interest.docx",
    "ORCID_Information.txt",
    "graphical_abstract.pdf",
    "ESWA_UPLOAD_CHECKLIST.md",
]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    # Title page PDF if not present
    if not os.path.exists(os.path.join(SUB, "Title_Page.pdf")):
        import subprocess
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "Title_Page.tex"],
                       cwd=SUB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Archive A: the five upload items + graphical abstract + checklist
    z1 = os.path.join(EM, "ESWA_upload_kit_5items.zip")
    missing = []
    with zipfile.ZipFile(z1, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in FORM_FILES:
            p = os.path.join(SUB, f)
            if os.path.exists(p):
                zf.write(p, f)
            else:
                missing.append(f)
    print("wrote", z1, "missing", missing)

    # Archive B: anonymized editable source for the double-blind manuscript
    z2 = os.path.join(EM, "ESWA_anonymous_manuscript_source.zip")
    with zipfile.ZipFile(z2, "w", zipfile.ZIP_DEFLATED) as zf:
        for dp, dns, fns in os.walk(ANON):
            dns.sort(); fns.sort()
            for fn in fns:
                # ship only source + compiled pdf, not aux/log artifacts
                if fn.endswith((".aux", ".log", ".bbl", ".blg", ".out", ".toc")):
                    continue
                full = os.path.join(dp, fn)
                zf.write(full, os.path.join("anonymous", os.path.relpath(full, ANON)))
    print("wrote", z2)

    for z in (z1, z2):
        with zipfile.ZipFile(z) as zf:
            bad = zf.testzip()
        print(os.path.basename(z), "size", os.path.getsize(z),
              "sha256", sha256(z)[:16], "crc_ok", bad is None)


if __name__ == "__main__":
    main()

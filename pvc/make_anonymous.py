# -*- coding: utf-8 -*-
"""Build the ESWA double-anonymized manuscript from the cas-dc submission source.

Creates EM_upload/eswa_submission/anonymous/ with all editable sources.
Removes every identity marker: author name, affiliation, email, ORCID,
CRediT names, funding/acknowledgements, biography, competing-interest text,
and the identifying GitHub username / archive path. The data/code link is
replaced by an anonymized pointer (real URL stays on the title page).
"""
from __future__ import annotations
import io, os, re, shutil
import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "submission", "neurocomputing")
PROJ = os.path.dirname(ROOT)
OUT = os.path.join(PROJ, "EM_upload", "eswa_submission", "anonymous")

COPY = [
    "cas-dc.cls", "cas-common.sty", "cas-model2-names.bst", "references.bib",
    "pvc_system.tex", "algorithm1.tex", "a2_proofs.tex", "cert_table.tex",
    "tables.tex", "tables_appendix.tex", "round3_addenda.tex",
    "elliptic2_gnn_table.tex", "elliptic2_probe_table.tex",
    "amlsim_valid_table.tex", "amlsim_tcl_table.tex", "cert_masked_table.tex",
]


def anonymize_main(s):
    # frontmatter shell -> neutral author block
    a = s.find(r"\begin{document}")
    b = s.find(r"\begin{abstract}", a)
    shell = s[a:b]
    shell = re.sub(r"\\shortauthors\{[^}]*\}\n", "", shell)
    shell = re.sub(r"\\author\[1\]\{.*?role=Corresponding author\]\n", "", shell, flags=re.S)
    shell = re.sub(r"\\ead\{[^}]*\}\n", "", shell)
    shell = re.sub(r"\\address\[1\]\{[^}]*\}\n", "", shell)
    shell = re.sub(r"\\cortext\[cor1\]\{[^}]*\}\n", "", shell)
    s = s[:a] + shell + s[b:]

    # remove the whole Declarations section (title page carries it)
    a = s.find(r"\section*{Declarations}")
    b = s.find(r"\appendix", a)
    if a >= 0 and b > a:
        s = s[:a] + s[b:]

    # anonymize data/code pointer (keep the statement, drop identifying URL/path)
    s = re.sub(
        r"checksums are released at \\url\{[^}]*\}\s*\(tagged release v1\.23\)\.",
        "checksums are released in a public repository (link and DOI given on the title page "
        "and in the submission system).", s)
    s = s.replace(
        r"(tagged release v1.23). The repository excludes large raw datasets and the journal submission",
        "The repository excludes large raw datasets and the journal submission")
    s = s.replace(
        r"package; download scripts and a SHA256 manifest (\texttt{EM\_upload/LATEX\_UPLOAD\_MANIFEST.md} in",
        r"package; download scripts and a SHA256 manifest (in")
    s = s.replace(r"the submission archive) are included for byte-level verification of every reported number.",
                  r"the submission archive) are included for byte-level verification of every reported number.")
    return s


def anonymize_addenda(s):
    s = re.sub(r"are released at \\url\{[^}]*\}\.",
               "are released in a public repository (link given on the title page).", s)
    return s


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    for f in COPY:
        src = os.path.join(SRC, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, f))
    figsrc = os.path.join(SRC, "figures")
    if os.path.isdir(figsrc):
        shutil.copytree(figsrc, os.path.join(OUT, "figures"))

    main_src = os.path.join(SRC, "main_casdc.tex")
    s = io.open(main_src, encoding="utf-8").read()
    s = anonymize_main(s)
    io.open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8").write(s)

    ap = os.path.join(OUT, "round3_addenda.tex")
    s = io.open(ap, encoding="utf-8").read()
    io.open(ap, "w", encoding="utf-8").write(anonymize_addenda(s))

    # compile
    import subprocess
    for cmd in (["xelatex", "-interaction=nonstopmode", "main.tex"],
                ["bibtex", "main"],
                ["xelatex", "-interaction=nonstopmode", "main.tex"],
                ["xelatex", "-interaction=nonstopmode", "main.tex"]):
        subprocess.run(cmd, cwd=OUT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = io.open(os.path.join(OUT, "main.log"), encoding="utf-8", errors="ignore").read().splitlines()
    print("anonymous compile errors:", sum(1 for l in log if l.startswith("!")),
          "undefined:", sum(1 for l in log if "Reference " in l and "undefined" in l))

    # identity scan over all shared text sources + compiled PDF text
    pats = ["xiaole", "hanxiaoleop", "0009-0009", "qilu", "hanxiaole666", "xiaolei"]
    hits = []
    for fn in os.listdir(OUT):
        if fn.endswith(".tex") or fn.endswith(".bib"):
            t = io.open(os.path.join(OUT, fn), encoding="utf-8", errors="ignore").read().lower()
            for p in pats:
                if p in t:
                    hits.append((fn, p))
    print("identity hits in sources:", hits)

    # strip PDF metadata
    try:
        d = pymupdf.open(os.path.join(OUT, "main.pdf"))
        d.set_metadata({"title": "Anonymous submission", "author": "", "subject": "",
                        "keywords": "", "creator": "", "producer": ""})
        d.save(os.path.join(OUT, "main_anon.pdf"), garbage=4, deflate=True)
        d.close()
        os.replace(os.path.join(OUT, "main_anon.pdf"), os.path.join(OUT, "main.pdf"))
        print("pdf metadata anonymized")
    except Exception as e:
        print("pdf metadata step:", e)

    t = "".join(p.get_text() for p in pymupdf.open(os.path.join(OUT, "main.pdf"))).lower()
    print("identity hits in PDF:", [p for p in pats if p in t])


if __name__ == "__main__":
    main()

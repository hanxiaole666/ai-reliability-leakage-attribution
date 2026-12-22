# -*- coding: utf-8 -*-
"""Generate ESWA submission form files: Highlights, Declaration of Interest, ORCID info."""
from __future__ import annotations
import os
from docx import Document
from docx.shared import Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
OUT = os.path.join(PROJ, "EM_upload", "eswa_submission")
os.makedirs(OUT, exist_ok=True)

HIGHLIGHTS = [
    "A three-valued auditor certifies protocols by decision-time information.",
    "Random splitting inflates Elliptic PR-AUC by 0.418, mostly co-location.",
    "A count-matched control shows neighbour count, not labels, drives the gain.",
    "Test-label-free EM prior adaptation nears an oracle calibrator within 0.003 ECE.",
    "Auditor returns VALID on a simulator with event order; real graphs stay QUALIFIED.",
]

def add_para(doc, text, bold=False, size=11):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    return p

# 1. Highlights (file name contains "highlights")
doc = Document()
add_para(doc, "Highlights", bold=True, size=14)
for h in HIGHLIGHTS:
    doc.add_paragraph(h, style="List Bullet")
p = os.path.join(OUT, "Highlights.docx")
doc.save(p)
assert all(len(h) <= 85 for h in HIGHLIGHTS)
print("wrote", p, "lengths", [len(h) for h in HIGHLIGHTS])

# 2. Declaration of interest (Elsevier declarations-tool equivalent content)
doc = Document()
add_para(doc, "Declaration of competing interests", bold=True, size=14)
add_para(doc,
    "The author declares no competing financial or non-financial interests.")
add_para(doc,
    "This statement corresponds to the \"I have nothing to declare\" option in the "
    "Elsevier Declaration of Interests tool. No signatures are required. Complete the "
    "declarations tool in Editorial Manager and upload the generated Word document; "
    "this file records the same declaration for the submission record.")
p = os.path.join(OUT, "Declaration_of_Interest.docx")
doc.save(p)
print("wrote", p)

# 3. ORCID information
txt = """ORCID INFORMATION — ESWA submission
=====================================
Author: Xiaole Han
ORCID iD: 0009-0009-9611-2368
ORCID URL: https://orcid.org/0009-0009-9611-2368
Role: Corresponding author

Action in Editorial Manager:
1. Enter the ORCID iD in the author profile for Xiaole Han at the author-details step.
2. The ORCID iD is also embedded in the paper via the cas-dc author key
   \\author[1]{...}[orcid=0009-0009-9611-2368], which renders the front-page
   footnote "ORCID(s): 0009-0009-9611-2368 (X. Han)" in the title-page build.
3. The anonymized manuscript deliberately contains no ORCID; the identifier appears
   only on the separate Title Page and in the submission system.
"""
p = os.path.join(OUT, "ORCID_Information.txt")
io = open(p, "w", encoding="utf-8"); io.write(txt); io.close()
print("wrote", p)

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAD = re.compile(r"\b(?:PLACE|TODO|XXX|TBD)\b", re.IGNORECASE)
BOLD = re.compile(r"\*\*[^*\n]+\*\*")


def _printable_sources():
    return [ROOT / "submission" / "tifs" / "main.tex",
            ROOT / "submission" / "tifs" / "tables.tex"]


def test_no_text_placeholders_in_printable_sources():
    for p in _printable_sources():
        if p.exists():
            assert not BAD.search(p.read_text(encoding="utf-8")), p


def test_no_markdown_bold_in_tex():
    for p in _printable_sources():
        if p.exists():
            assert not BOLD.search(p.read_text(encoding="utf-8")), p


def test_no_photo_placeholder_in_pdf():
    pdf = ROOT / "submission" / "tifs" / "main.pdf"
    tool = shutil.which("pdftotext")
    if not pdf.exists() or not tool:
        return
    text = subprocess.run([tool, str(pdf), "-"], capture_output=True, text=True).stdout
    assert "PLACE PHOTO HERE" not in text.replace("\n", " ")

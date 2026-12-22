import tempfile
from pathlib import Path

from verify_consistency import scan_table_anchors


def _write_files(td: Path, anchor: str, table_value: str):
    main = td / "main.tex"
    tables = td / "tables.tex"
    main.write_text(f"The statistic is 0.602 ({anchor}).", encoding="utf-8")
    tables.write_text(
        "\\begin{table}[!t]\n\\caption{QA}\n\\label{tab:robust}\n"
        "\\begin{tabular}{lr}\n\\toprule\nA & 0.725 \\\\\n"
        f"B & {table_value} \\\\\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n",
        encoding="utf-8",
    )
    return [main, tables]


def test_table_anchor_gate_accepts_number_in_rows():
    with tempfile.TemporaryDirectory() as td:
        files = _write_files(Path(td), "last row of \\tabref{tab:robust}", "0.602")
        assert scan_table_anchors(files) == []


def test_table_anchor_gate_flags_stale_anchor():
    with tempfile.TemporaryDirectory() as td:
        files = _write_files(Path(td), "last row of \\tabref{tab:robust}", "0.078")
        gaps = scan_table_anchors(files)
        assert gaps and gaps[0]["issue"] == "stale_table_anchor"


def test_unescaped_percent_gate():
    import tempfile
    from verify_consistency import scan_unescaped_percent
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "main.tex"
        bad.write_text("loss is 47%/25%\\%\n", encoding="utf-8")
        findings = scan_unescaped_percent([bad])
        assert findings and all(f["issue"] == "unescaped_percent" for f in findings)
        bad.write_text("loss is 47\\%/25\\%\n", encoding="utf-8")
        assert scan_unescaped_percent([bad]) == []

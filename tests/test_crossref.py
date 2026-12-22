from pathlib import Path

from verify_consistency import scan_crossrefs, scan_intervals, scan_tables


def test_crossref_detects_missing_number(tmp_path: Path):
    main = tmp_path / "main.tex"
    tables = tmp_path / "tables.tex"
    main.write_text("The score is $0.999$; threshold $0.900$.", encoding="utf-8")
    tables.write_text("0.999", encoding="utf-8")
    runs = tmp_path / "runs_elliptic"
    runs.mkdir()
    (runs / "analysis_crossref_numbers.csv").write_text("value,source\n0.900,derived\n", encoding="utf-8")
    assert scan_crossrefs([main, tables], runs) == []


def test_crossref_fails_without_source(tmp_path: Path):
    main = tmp_path / "main.tex"
    tables = tmp_path / "tables.tex"
    main.write_text("The score is $0.999$.", encoding="utf-8")
    tables.write_text("no numbers", encoding="utf-8")
    runs = tmp_path / "runs_elliptic"
    runs.mkdir()
    gaps = scan_crossrefs([main, tables], runs)
    assert gaps and gaps[0]["detail"] == "0.999"


def test_scan_tables_rejects_internal_code():
    tex = r"""
\begin{table}[!t]
\caption{Bad table uses E4.}
\label{tab:bad}
\begin{tabular}{lr}
A & 0.500 \\
FULL l0 & 0.400 \\
\end{tabular}
\end{table}
"""
    findings = scan_tables([_Temp(tex)])
    issues = {f["issue"] for f in findings}
    assert "internal_code" in issues
    assert "code_label" in issues


class _Temp:
    def __init__(self, text):
        import tempfile
        self._f = tempfile.NamedTemporaryFile("w", suffix="tables.tex", delete=False, encoding="utf-8")
        self._f.write(text)
        self._f.close()
        self.name = "tables.tex"

    @property
    def _path(self):
        from pathlib import Path
        return Path(self._f.name)

    def exists(self):
        return self._path.exists()

    def read_text(self, encoding="utf-8"):
        return self._path.read_text(encoding=encoding)

    def __fspath__(self):
        return str(self._path)


def test_interval_gate_checks_order(tmp_path: Path):
    main = tmp_path / "main.tex"
    main.write_text("Collapse is $0.010$--$0.307$; ECE $0.027$--$0.032$.", encoding="utf-8")
    runs = tmp_path / "runs_elliptic"
    runs.mkdir()
    (runs / "analysis_interval_checks.csv").write_text(
        "context,lower,upper,source\npost43,0.010,0.307,ts\nece,0.027,0.032,cal\n",
        encoding="utf-8")
    assert scan_intervals([main], runs) == []


def test_interval_gate_rejects_swapped_endpoints(tmp_path: Path):
    main = tmp_path / "main.tex"
    main.write_text("Collapse is $0.008$--$0.307$.", encoding="utf-8")
    runs = tmp_path / "runs_elliptic"
    runs.mkdir()
    (runs / "analysis_interval_checks.csv").write_text(
        "context,lower,upper,source\npost43,0.010,0.307,ts\n", encoding="utf-8")
    gaps = scan_intervals([main], runs)
    assert gaps and gaps[0]["issue"] == "unvalidated_interval"

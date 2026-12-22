import tempfile
from pathlib import Path

from table_qa import validate_block
from verify_consistency import scan_tables


def test_scan_tables_detects_duplicate_header_and_leading_zero():
    tex = r"""
\begin{table}[!t]
\caption{Bad table.}
\label{tab:bad}
\begin{tabular}{lrr}
A & .582 & .582 \\
0.5 & 0.700 $\pm$ & 0.582 \\
\end{tabular}
\end{table}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tables.tex"
        p.write_text(tex, encoding="utf-8")
        findings = scan_tables([p])
    issues = {f["issue"] for f in findings}
    assert "duplicate_header" in issues
    assert "leading_zero" in issues
    assert "empty_sd" in issues


def test_scan_tables_accepts_clean_excerpt():
    tex = r"""
\begin{table}[!t]
\caption{Clean table.}
\label{tab:clean}
\begin{tabular}{lrr}
Model & PR-AUC & Seeds \\
xgb & 0.692 $\pm$ 0.004 & 10 \\
\end{tabular}
\end{table}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tables.tex"
        p.write_text(tex, encoding="utf-8")
        assert scan_tables([p]) == []


def _table(rows, spec="lrr", header="Model & A & B"):
    return "\n".join([
        "\\begin{table}[!t]", "\\caption{QA test}",
        "\\begin{tabular}{" + spec + "}", "\\toprule",
        header + " \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{table}", "",
    ])


def test_structural_qa_accepts_clean_table():
    rows = ["sage & 0.582 $\\pm$ 0.038 & [0.037, 0.047] \\\\"]
    assert validate_block(_table(rows)) == []


def test_structural_qa_catches_regression_patterns():
    rows = [
        "sage & .582 & 0.047 \\\\",
        "xgb & 0.985 $\\pm$ & [0.037 0.047] \\\\",
        "xgb & 0.985 $\\pm$ & [0.037 0.047] \\\\",
        "g & 0.500 & 0.040 \\\\",
        "bad & 0.400 & 0.020 & 10 \\\\",
    ]
    issues = {f["issue"] for f in validate_block(_table(rows))}
    for expected in ("leading_zero", "empty_sd", "broken_ci", "duplicate_row",
                     "stray_fragment", "column_count"):
        assert expected in issues


def test_structural_qa_checks_headers_and_lambda_labels():
    bad = _table(["RAC-SAGE FULL $\\lambda=$ & 0.416 & 10 \\\\"],
                 spec="lrr", header="Mean R & Median R & Mean|")
    issues = {f["issue"] for f in validate_block(bad)}
    assert {"r2_header", "absr_header", "lambda_label"} <= issues


def test_structural_qa_flags_pollution_and_empty_body():
    polluted = r"""
\begin{table}[!t]
\caption{Bad table}
\label{tab:leak}
\begin{tabular}{lr}
\toprule
Protocol & PR-AUC \\
P1 & 0.919 ± 品牌制造 \\
\bottomrule
\end{tabular}
\end{table}
"""
    issues = {f["issue"] for f in validate_block(polluted)}
    assert "non_ascii_pollution" in issues

    empty = r"""
\begin{table}[!t]
\caption{Empty table}
\label{tab:amlsim}
\begin{tabular}{lr}
\toprule
Protocol & PR-AUC \\
\midrule
\bottomrule
\end{tabular}
\end{table}
"""
    issues = {f["issue"] for f in validate_block(empty)}
    assert "empty_table" in issues


def test_structural_qa_flags_caption_body_mismatch():
    tex = r"""
\begin{table}[!t]
\caption{Timestep table}
\label{tab:timestep}
\begin{tabular}{lr}
\toprule
Perturbation & PR-AUC \\
P1 & 0.919 \\
\bottomrule
\end{tabular}
\end{table}
"""
    issues = {f["issue"] for f in validate_block(tex)}
    assert "caption_body_mismatch" in issues

#!/usr/bin/env python3
"""Traceability gate: manuscript numbers and text must come from verified sources.

Runs without arguments:
  - hashes every result CSV
  - checks all experiment cells are completed
  - lists unresolved [FILL_...] numeric placeholders
  - scans manuscript sources for text placeholders (PLACE/TODO/XXX/TBD)
    and Markdown bold markers that would appear verbatim in LaTeX
  - asserts table headers are unique, PR-AUC cells have leading zeros,
    ± values are non-empty, CIs are intact, no HTML markers or internal codes remain,
    and every three-decimal number in main.tex is traceable to tables or analysis_crossref_numbers.csv;
    interval endpoints are checked against analysis_interval_checks.csv
  - checks the AMLSim and Elliptic2 portability result directories
  - writes runs/consistency_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from table_qa import scan_tables as scan_table_structure

HERE = Path(__file__).resolve().parent
TEXT_PLACEHOLDER_RE = re.compile(r"\b(?:PLACE|TODO|XXX|TBD)\b", re.IGNORECASE)
MARKDOWN_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*")
TABLE_BLOCK_RE = re.compile(r"\\begin\{table\*?\}(?:\[[^\]]*\])?(.*?)\\end\{table\*?\}", re.S)
LEADING_ZERO_RE = re.compile(r"(?<![\d.])\.\d+")
EMPTY_SD_RE = re.compile(r"\$\\pm\$\s*(?:&|\\\\|$)")
HTML_MARKER_RE = re.compile(r"<\s*br\s*/?>|<\s*/?\s*p\s*>", re.IGNORECASE)
INTERNAL_CODE_RE = re.compile(r"\bE\d+\b")
CODE_LABEL_RE = re.compile(r"\b(?:FULL[_ ]l0|FULL[_ ]l05|FULL[_ ]l2)\b")
MAIN_NUMBER_RE = re.compile(r"(?<![\d.])0\.\d{3}(?!\d)")
TABLE_NUMBER_RE = re.compile(r"(?<![\d.])0\.\d{3,}(?!\d)")
INTERVAL_RE = re.compile(r"\$(0\.\d{3})\$--\$(0\.\d{3})\$")
TABLE_ANCHOR_RE = re.compile(r"(?:last|first|second|third) row of \\tabref\{tab:([^}]+)\}")
UNESCAPED_PERCENT_RE = re.compile(r"(?<!\\)%")


def strip_latex(s: str) -> str:
    s = s.strip().rstrip("\\").strip()
    s = s.replace("$\\lambda=0.05$", "lambda=0.05").replace("$\\lambda=0.2$", "lambda=0.2")
    s = s.replace("$\\lambda=0$", "lambda=0")
    return re.sub(r"\s+", " ", s).strip()


def scan_tables(files: list[Path]) -> list[dict]:
    """Regex-level QA for rendered LaTeX tables."""
    findings: list[dict] = []
    for path in files:
        if path.name not in ("tables.tex", "tables_appendix.tex") or not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for bi, block in enumerate(TABLE_BLOCK_RE.finditer(text), 1):
            body = block.group(1)
            caption = re.search(r"\\caption\{(.*?)\}", body, re.S)
            caption = strip_latex(caption.group(1)) if caption else f"table#{bi}"
            rows = [ln.strip() for ln in body.splitlines() if "&" in ln and "\\\\" in ln]
            if rows:
                header = [strip_latex(c) for c in rows[0].split("&")]
                if len(header) != len(set(header)):
                    findings.append({"file": str(path), "table": caption,
                                     "issue": "duplicate_header", "detail": header})
                if "RAC-SAGE audit" in caption:
                    expected = ["Seed", "LOCAL", "FULL lambda=0", "FULL lambda=0.05", "FULL lambda=0.2"]
                    if [strip_latex(h) for h in header] != expected:
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "header_config_mismatch",
                                         "detail": header})
            for ri, row in enumerate(rows, 1):
                for ci, cell in enumerate(row.split("&"), 1):
                    c = strip_latex(cell)
                    if LEADING_ZERO_RE.search(c):
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "leading_zero", "detail": f"row {ri} col {ci}: {c}"})
                    if "$\\pm$" in c and EMPTY_SD_RE.search(cell):
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "empty_sd", "detail": f"row {ri} col {ci}: {c}"})
                    if c.count("$\\pm$") > 1:
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "duplicate_pm", "detail": f"row {ri} col {ci}: {c}"})
                    if ("[" in c and "]" not in c) or ("]" in c and "[" not in c):
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "broken_ci", "detail": f"row {ri} col {ci}: {c}"})
                    if HTML_MARKER_RE.search(cell):
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "html_marker", "detail": f"row {ri} col {ci}: {c}"})
                    if INTERNAL_CODE_RE.search(cell) or INTERNAL_CODE_RE.search(caption):
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "internal_code", "detail": f"row {ri} col {ci}: {c}"})
                    if CODE_LABEL_RE.search(cell):
                        findings.append({"file": str(path), "table": caption,
                                         "issue": "code_label", "detail": f"row {ri} col {ci}: {c}"})
    return findings


def scan_crossrefs(files: list[Path], runs: Path) -> list[dict]:
    """Every three-decimal result number in main.tex must be traceable."""
    main_numbers: set[str] = set()
    table_numbers: set[str] = set()
    tifs_main = [p for p in files if p.name == "main.tex" and "tifs" in [x.lower() for x in p.parts]]
    tifs_tables = [p for p in files if p.name in ("tables.tex", "tables_appendix.tex") and "tifs" in [x.lower() for x in p.parts]]
    main_files = tifs_main or [p for p in files if p.name == "main.tex"]
    table_files = tifs_tables or [p for p in files if p.name in ("tables.tex", "tables_appendix.tex")]
    for path in main_files:
        if path.exists():
            main_numbers.update(MAIN_NUMBER_RE.findall(path.read_text(encoding="utf-8")))
    for path in table_files:
        if not path.exists():
            continue
        for token in TABLE_NUMBER_RE.findall(path.read_text(encoding="utf-8")):
            table_numbers.add(f"{float(token):.3f}")
    cross = runs / "analysis_crossref_numbers.csv"
    if cross.exists():
        frame = pd.read_csv(cross, encoding="utf-8-sig")
        table_numbers.update(f"{float(v):.3f}" for v in frame["value"].astype(str))
    missing = sorted(main_numbers - table_numbers)
    return [{"file": "main.tex", "issue": "uncrossreferenced_number", "detail": v}
            for v in missing]


def scan_table_anchors(files: list[Path]) -> list[dict]:
    """Flag prose anchors that point to numbers no longer present in table rows."""
    mains = [p for p in files if p.name == "main.tex" and "tifs" in [x.lower() for x in p.parts]]
    mains = mains or [p for p in files if p.name == "main.tex"]
    tables = [p for p in files if p.name in ("tables.tex", "tables_appendix.tex")]
    table_text = "\n".join(p.read_text(encoding="utf-8") for p in tables if p.exists())
    findings = []
    for path in mains:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for m in TABLE_ANCHOR_RE.finditer(text):
            label = m.group(1)
            block = re.search(
                r"\\begin\{table\*?\}.*?\\label\{tab:" + re.escape(label) +
                r"\}.*?\\end\{table\*?\}", table_text, re.S)
            if not block:
                findings.append({"file": str(path), "issue": "missing_table_anchor", "detail": label})
                continue
            rows = "\n".join(ln for ln in block.group(0).splitlines() if "&" in ln and ln.strip().endswith("\\\\"))
            row_nums = set(re.findall(r"0\.\d{3}", rows))
            context = text[max(0, m.start() - 180): m.end() + 180]
            prose_nums = set(re.findall(r"0\.\d{3}", context))
            if prose_nums and not (prose_nums & row_nums):
                findings.append({"file": str(path), "issue": "stale_table_anchor",
                                 "detail": f"{m.group(0)}: {sorted(prose_nums)}"})
    return findings


def scan_unescaped_percent(files: list[Path]) -> list[dict]:
    """Flag raw % chars that would comment out the rest of a LaTeX source line."""
    findings = []
    for path in files:
        if path.suffix != ".tex" or not path.exists():
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            for match in UNESCAPED_PERCENT_RE.finditer(line):
                findings.append({"file": str(path), "issue": "unescaped_percent",
                                 "detail": f"line {lineno}, col {match.start() + 1}"})
    return findings


def scan_figure_sources(files: list[Path]) -> list[dict]:
    """Check that all included figures exist and the stale model-ranking figure is absent."""
    findings = []
    for path in files:
        if (path.name != "main.tex" or not path.exists()
                or "tifs" not in [part.lower() for part in path.parts]):
            continue
        text = path.read_text(encoding="utf-8")
        for rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            if rel.endswith("models.pdf"):
                findings.append({"file": str(path), "issue": "stale_figure_source",
                                 "detail": "models.pdf is not table-III sourced"})
            target = path.parent / rel
            if not target.exists():
                findings.append({"file": str(path), "issue": "missing_figure",
                                 "detail": rel})
    return findings


def scan_uncited_figures(files: list[Path]) -> list[dict]:
    """Flag figure labels that are never cited in the main manuscript."""
    findings = []
    for path in files:
        if (path.name != "main.tex" or not path.exists()
                or "tifs" not in [part.lower() for part in path.parts]):
            continue
        text = path.read_text(encoding="utf-8")
        labels = set(re.findall(r"\\label\{(fig:[^}]+)\}", text))
        refs = set(re.findall(r"\\(?:figref|ref)\{(fig:[^}]+)\}", text))
        for label in sorted(labels - refs):
            findings.append({"file": str(path), "issue": "uncited_figure",
                             "detail": label})
    return findings


def scan_overfull(log_path: Path, threshold: float = 20.0) -> list[dict]:
    """Fail the build on large Overfull hbox warnings in the final LaTeX log."""
    if not log_path.exists():
        return [{"file": str(log_path), "issue": "missing_latex_log",
                 "detail": "compile main.tex before verification"}]
    findings = []
    pattern = re.compile(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\]\n]*")
    for lineno, line in enumerate(log_path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        match = pattern.search(line)
        if match and float(match.group(1)) > threshold:
            findings.append({"file": str(log_path), "issue": "overfull_hbox",
                             "detail": f"line {lineno}: {match.group(1)}pt"})
    return findings


def scan_intervals(files: list[Path], runs: Path) -> list[dict]:
    """Check that three-decimal prose intervals match result-file min/max pairs."""
    main_files = [p for p in files if p.name == "main.tex" and "tifs" in [x.lower() for x in p.parts]]
    main_files = main_files or [p for p in files if p.name == "main.tex"]
    prose = []
    for path in main_files:
        if path.exists():
            prose.extend(INTERVAL_RE.findall(path.read_text(encoding="utf-8")))
    path = runs / "analysis_interval_checks.csv"
    known = set()
    if path.exists():
        frame = pd.read_csv(path, encoding="utf-8-sig")
        known = {(f"{float(a):.3f}", f"{float(b):.3f}") for a, b in
                 zip(frame["lower"], frame["upper"])}
    return [{"file": "main.tex", "issue": "unvalidated_interval", "detail": f"{a}--{b}"}
            for a, b in prose if (a, b) not in known]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manuscript_sources(manuscript: Path) -> list[Path]:
    """Sources that become printable manuscript text (not response/cover letters)."""
    files: list[Path] = []
    files.extend(sorted((HERE / "manuscript").glob("*.md")))
    for sub in sorted((HERE / "submission").iterdir()):
        if not sub.is_dir():
            continue
        for name in ("main.tex", "tables.tex", "tables_appendix.tex"):
            p = sub / name
            if p.exists():
                files.append(p)
    if manuscript.exists() and manuscript not in files:
        files.append(manuscript)
    # stable, de-duplicated
    return sorted({p.resolve() for p in files})


def scan_sources(files: list[Path]) -> tuple[list[dict], list[dict]]:
    text_placeholders: list[dict] = []
    markdown_bold: list[dict] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for m in TEXT_PLACEHOLDER_RE.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            text_placeholders.append({"file": str(path), "line": line, "token": m.group(0)})
        if path.suffix.lower() == ".tex":
            for m in MARKDOWN_BOLD_RE.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                markdown_bold.append({"file": str(path), "line": line, "token": m.group(0)})
    return text_placeholders, markdown_bold


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(HERE / "runs_elliptic"))
    ap.add_argument("--manuscript", default=str(HERE / "manuscript" / "draft_filled.md"))
    args = ap.parse_args()

    runs = Path(args.runs)
    manuscript = Path(args.manuscript)
    csvs = sorted(runs.glob("*.csv"))
    catalog = {}
    for path in csvs:
        try:
            frame = pd.read_csv(path)
            catalog[path.name] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "rows": int(len(frame)),
                "columns": list(frame.columns),
            }
        except Exception as exc:
            catalog[path.name] = {"error": f"{type(exc).__name__}: {exc}"}

    completed = None
    if "summary.csv" in catalog:
        frame = pd.read_csv(runs / "summary.csv")
        if "completed" in frame.columns:
            completed = {"total": int(len(frame)), "completed": int(frame["completed"].sum())}

    sources = manuscript_sources(manuscript)
    unresolved: list[str] = []
    if manuscript.exists():
        unresolved = re.findall(r"\[FILL[^\]]*\]", manuscript.read_text(encoding="utf-8"))
    text_placeholders, markdown_bold = scan_sources(sources)
    table_qa = scan_tables(sources)
    structure_qa = scan_table_structure(sources)
    crossrefs = scan_crossrefs(sources, runs)
    anchors = scan_table_anchors(sources)
    percent = scan_unescaped_percent(sources)
    figures = scan_figure_sources(sources)
    uncited_figures = scan_uncited_figures(sources)
    overfull = scan_overfull(HERE / "submission" / "tifs" / "c3.log")
    intervals = scan_intervals(sources, runs)

    extra_runs = {}
    for name in ("runs_amlsim", "runs_elliptic2_v2"):
        path = HERE / name
        if not path.exists():
            continue
        summary = path / "summary.csv"
        audit = path / "data_audit.json"
        if not summary.exists() or not audit.exists():
            extra_runs[name] = {"ready": False, "reason": "missing summary or data_audit"}
            continue
        frame = pd.read_csv(summary)
        done = bool("completed" in frame.columns and frame["completed"].all())
        extra_runs[name] = {"ready": done, "cells": int(len(frame)),
                            "source": json.loads(audit.read_text(encoding="utf-8")).get("source")}
    extra_ready = bool(extra_runs) and all(v.get("ready") for v in extra_runs.values())

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "runs_dir": str(runs),
        "manuscript": str(manuscript),
        "result_catalog": catalog,
        "experiment_cells": completed,
        "unresolved_placeholders": unresolved,
        "text_placeholders": text_placeholders,
        "markdown_bold_in_tex": markdown_bold,
        "table_qa": table_qa,
        "table_structure_qa": structure_qa,
        "cross_reference_gaps": crossrefs,
        "table_anchor_gaps": anchors,
        "unescaped_percent": percent,
        "figure_source_gaps": figures,
        "uncited_figure_gaps": uncited_figures,
        "overfull_hbox": overfull,
        "interval_gaps": intervals,
        "extra_runs": extra_runs,
        "submission_ready": bool(
            completed and completed["total"] == completed["completed"]
            and len(unresolved) == 0
            and len(text_placeholders) == 0
            and len(markdown_bold) == 0
            and len(table_qa) == 0
            and len(structure_qa) == 0
            and len(crossrefs) == 0
            and len(anchors) == 0
            and len(percent) == 0
            and len(figures) == 0
            and len(uncited_figures) == 0
            and len(overfull) == 0
            and len(intervals) == 0
            and extra_ready
            and (runs / "data_audit.json").exists()
            and json.loads((runs / "data_audit.json").read_text(encoding="utf-8")).get("source") == "elliptic"
        ),
    }
    out = runs / "consistency_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(out),
        "cells": completed,
        "csv_files": len(csvs),
        "unresolved_placeholders": len(unresolved),
        "text_placeholders": len(text_placeholders),
        "markdown_bold_in_tex": len(markdown_bold),
        "table_qa": len(table_qa),
        "table_structure_qa": len(structure_qa),
        "cross_reference_gaps": len(crossrefs),
        "table_anchor_gaps": len(anchors),
        "unescaped_percent": len(percent),
        "figure_source_gaps": len(figures),
        "uncited_figure_gaps": len(uncited_figures),
        "overfull_hbox": len(overfull),
        "interval_gaps": len(intervals),
        "extra_runs": {k: v.get("ready") for k, v in extra_runs.items()},
        "submission_ready": report["submission_ready"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["submission_ready"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

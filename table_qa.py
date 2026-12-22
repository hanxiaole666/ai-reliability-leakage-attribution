#!/usr/bin/env python3
"""Structural QA for generated LaTeX tables.

Deterministic validator for the failure modes that repeatedly corrupted earlier
drafts: cell-level damage, column collapse, empty bodies, non-ASCII pollution and
caption/body mismatches. Multi-panel tables are validated panel by panel.
"""
from __future__ import annotations

import re
from pathlib import Path

TABLE_BLOCK_RE = re.compile(r"\\begin\{table\*?\}(?:\[[^\]]*\])?(.*?)\\end\{table\*?\}", re.S)
TABULAR_RE = re.compile(
    r"\\begin\{tabular\*?\}(?:\{[^{}]*\})?\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}(.*?)\\end\{tabular\*?\}",
    re.S,
)
CAPTION_RE = re.compile(r"\\caption\{(.*?)\}", re.S)
LABEL_RE = re.compile(r"\\label\{tab:([^}]+)\}")
ROW_END = "\\\\"
LEADING_ZERO_RE = re.compile(r"(?<![\d.])\.\d+")
EMPTY_SD_RE = re.compile(r"\$\\pm\$\s*(?:&|\\\\|$)")
HTML_RE = re.compile(r"<\s*br\s*/?>|<\s*/?\s*p\s*>", re.I)
INTERNAL_RE = re.compile(r"\bE\d+\b")
CODE_LABEL_RE = re.compile(r"\b(?:FULL[_ ]l0|FULL[_ ]l05|FULL[_ ]l2)\b")
LAMBDA_RE = re.compile(r"\\lambda=(?:0|0\.05|0\.2)")
STRAY_RE = re.compile(r"^\s*(?:g|p|j|y|d|lli|br)\s*$", re.I)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
SUSPICIOUS_RE = re.compile(r"\b(?:LOW|Baidu|品牌|微信|2023年)\b")
REQUIRED_TOKENS = {
    "leak": "Protocol", "robust": "Perturbation", "positive": "Probe",
    "sota": "P1", "fixedview": "Graph", "localtcl": "Model",
    "amlsim": "P1", "amlsimfolds": "Protocol", "elliptic2": "P4",
    "lfeat": "Source", "timestep": "Step", "fullcollapse": "raw",
    "temporal": "static", "evolve": "sage",
    "amlsimblock": "corrected", "p2bfixed": "P2",
}


def clean_cell(cell: str) -> str:
    return re.sub(r"\s+", " ", cell.strip().rstrip("\\").strip())


def spec_columns(spec: str) -> int:
    spec = re.sub(r"\\extracolsep\{[^}]*\}", "", spec)
    spec = re.sub(r"@\{[^}]*\}", "", spec)
    return len(re.findall(r"[lrc]|p\{[^}]*\}", spec))


def _validate_tab(tab, caption: str, label: str, source: str, bi: int, ti: int) -> list[dict]:
    findings: list[dict] = []
    expected = spec_columns(tab.group(1))
    body = tab.group(2)
    raw_rows = [ln.strip() for ln in body.splitlines()
                if "&" in ln and ln.strip().endswith(ROW_END)]
    if len(raw_rows) < 2:
        findings.append({"file": source, "table": caption, "issue": "empty_table",
                         "detail": f"block {bi} panel {ti}: {label or 'unlabelled'}"})
        return findings
    normalized = []
    header = [clean_cell(c) for c in raw_rows[0].split("&")]
    for i, cell in enumerate(header, 1):
        low = cell.lower()
        if "95\\%" in low and "ci" not in low:
            findings.append({"file": source, "table": caption, "issue": "ci_header",
                             "detail": f"panel {ti} header {i}: {cell}"})
        if "mean r" in low and "r^2" not in cell:
            findings.append({"file": source, "table": caption, "issue": "r2_header",
                             "detail": f"panel {ti} header {i}: {cell}"})
        if re.search(r"mean\s*\|", cell, re.I) and "|r|" not in cell:
            findings.append({"file": source, "table": caption, "issue": "absr_header",
                             "detail": f"panel {ti} header {i}: {cell}"})
    for ri, row in enumerate(raw_rows, 1):
        cells = row.split("&")
        if len(cells) != expected:
            findings.append({"file": source, "table": caption, "issue": "column_count",
                             "detail": f"panel {ti} row {ri}: got {len(cells)}, expected {expected}"})
        key = " | ".join(clean_cell(c) for c in cells)
        if key in normalized:
            findings.append({"file": source, "table": caption, "issue": "duplicate_row",
                             "detail": f"panel {ti} row {ri}: {key}"})
        normalized.append(key)
        for ci, cell in enumerate(cells, 1):
            c = clean_cell(cell)
            if LEADING_ZERO_RE.search(c):
                findings.append({"file": source, "table": caption, "issue": "leading_zero",
                                 "detail": f"panel {ti} row {ri} col {ci}: {c}"})
            if "$\\pm$" in c and EMPTY_SD_RE.search(cell):
                findings.append({"file": source, "table": caption, "issue": "empty_sd",
                                 "detail": f"panel {ti} row {ri} col {ci}: {c}"})
            if (("[" in c) != ("]" in c)) or (("[" in c and "]" in c and "," not in c)):
                findings.append({"file": source, "table": caption, "issue": "broken_ci",
                                 "detail": f"panel {ti} row {ri} col {ci}: {c}"})
            if HTML_RE.search(cell) or STRAY_RE.match(c):
                findings.append({"file": source, "table": caption, "issue": "stray_fragment",
                                 "detail": f"panel {ti} row {ri} col {ci}: {c}"})
            if CJK_RE.search(cell) or SUSPICIOUS_RE.search(cell):
                findings.append({"file": source, "table": caption, "issue": "non_ascii_pollution",
                                 "detail": f"panel {ti} row {ri} col {ci}: {c}"})
            if INTERNAL_RE.search(cell) or CODE_LABEL_RE.search(cell):
                findings.append({"file": source, "table": caption, "issue": "internal_code",
                                 "detail": f"panel {ti} row {ri} col {ci}: {c}"})
            if "RAC-SAGE FULL" in c and "\\lambda" in c and not LAMBDA_RE.search(c):
                findings.append({"file": source, "table": caption, "issue": "lambda_label",
                                 "detail": f"panel {ti} row {ri} col {ci}: {c}"})
    return findings


def validate_block(text: str, source: str = "tables.tex") -> list[dict]:
    findings: list[dict] = []
    for bi, block in enumerate(TABLE_BLOCK_RE.finditer(text), 1):
        body = block.group(1)
        cap = CAPTION_RE.search(body)
        caption = clean_cell(cap.group(1)) if cap else f"table#{bi}"
        label_m = LABEL_RE.search(body)
        label = label_m.group(1) if label_m else ""
        tabs = list(TABULAR_RE.finditer(body))
        if not tabs:
            findings.append({"file": source, "table": caption, "issue": "missing_tabular",
                             "detail": "no tabular environment"})
            continue
        all_rows = 0
        for ti, tab in enumerate(tabs, 1):
            findings.extend(_validate_tab(tab, caption, label, source, bi, ti))
            all_rows += sum(1 for ln in tab.group(2).splitlines()
                            if "&" in ln and ln.strip().endswith(ROW_END))
        if all_rows == 0:
            findings.append({"file": source, "table": caption, "issue": "empty_table",
                             "detail": label or f"table#{bi}"})
        expected_token = REQUIRED_TOKENS.get(label)
        tab_bodies = "\n".join(tab.group(2) for tab in tabs)
        if expected_token and expected_token.lower() not in tab_bodies.lower():
            findings.append({"file": source, "table": caption, "issue": "caption_body_mismatch",
                             "detail": f"{label}: expected token {expected_token}"})
    return findings


def scan_tables(files: list[Path]) -> list[dict]:
    findings: list[dict] = []
    for path in files:
        if path.name not in ("tables.tex", "tables_appendix.tex") or not path.exists():
            continue
        findings.extend(validate_block(path.read_text(encoding="utf-8"), str(path)))
    return findings


if __name__ == "__main__":
    import sys
    problems = scan_tables([Path(p) for p in sys.argv[1:]] or [Path("submission/tifs/tables.tex")])
    for item in problems:
        print(item)
    raise SystemExit(1 if problems else 0)

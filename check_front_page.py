#!/usr/bin/env python3
"""Mechanical front-page check: abstract completeness and sentence termination."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

PDF = Path("submission/tifs/main.pdf")


def extract_abstract(text: str) -> str:
    start = text.find("Abstract—")
    end = text.find("Index Terms—")
    if start < 0 or end < 0:
        raise RuntimeError("Could not locate Abstract/Index Terms on page 1")
    body = text[start + len("Abstract—"):end]
    body = re.sub(r"-\n(?=[a-z])", "", body)
    body = re.sub(r"\s+", " ", body).strip()
    return body


def main() -> None:
    if not PDF.exists():
        raise SystemExit(f"missing PDF: {PDF}")
    text = subprocess.run(["pdftotext", "-f", "1", "-l", "1", str(PDF), "-"],
                          check=True, capture_output=True, text=True).stdout
    abstract = extract_abstract(text)
    words = len(abstract.split())
    sentences = re.split(r"(?<=[.!?])\s+", abstract)
    incomplete = [s for s in sentences if not s.rstrip().endswith((".", "!", "?"))]
    print(f"abstract_words={words}")
    print(f"abstract_sentences={len(sentences)}")
    for i, sentence in enumerate(sentences, 1):
        print(f"{i:02d}. {sentence}")
    if words < 150 or words > 250:
        raise SystemExit(f"abstract length out of range: {words}")
    if incomplete:
        raise SystemExit(f"unterminated sentences: {incomplete}")
    print("front-page abstract check passed")


if __name__ == "__main__":
    main()

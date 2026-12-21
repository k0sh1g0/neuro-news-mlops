#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Быстрый конвертер отчёта (docs/OTCHET_PROEKTA.md) в готовый к сдаче DOCX.

Запуск:  python scripts\\make_otchet_docx.py (нужен пакет python-docx, см. requirements.txt)
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "OTCHET_PROEKTA.md"
OUT = ROOT / "docs" / "OTCHET_PROEKTA.docx"

ACCENT = RGBColor(0x1F, 0x3A, 0x5F)
BODY = "Times New Roman"
MONO = "Consolas"


def setup(doc):
    st = doc.styles["Normal"]
    st.font.name = BODY
    st.font.size = Pt(12)
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.line_spacing = 1.15
    for s in doc.sections:
        s.top_margin = Cm(2)
        s.bottom_margin = Cm(2)
        s.left_margin = Cm(2.5)
        s.right_margin = Cm(1.5)


def add_runs(par, text, size=None):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = MONO
            r.font.size = Pt((size or 12) - 2)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = par.add_run(part[1:-1]); r.italic = True
        else:
            r = par.add_run(part)
        if size and r.font.name != MONO:
            r.font.size = Pt(size)


def add_heading(doc, text, level):
    h = doc.add_heading("", level=level)
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            r = h.add_run(part[1:-1]); r.font.name = MONO
        else:
            r = h.add_run(part.replace("**", "")); r.font.name = BODY
        r.font.color.rgb = ACCENT
    if level == 1:
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_code(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.5)
    par.paragraph_format.space_after = Pt(7)
    for i, ln in enumerate(text.split("\n")):
        if i:
            par.add_run().add_break()
        r = par.add_run(ln)
        r.font.name = MONO
        r.font.size = Pt(8.5)


def add_table(doc, rows):
    hdr = rows[0]
    tbl = doc.add_table(rows=1, cols=len(hdr))
    tbl.style = "Table Grid"
    for i, t in enumerate(hdr):
        c = tbl.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(t.replace("**", ""))
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.name = BODY
    for row in rows[1:]:
        cells = tbl.add_row().cells
        for i, t in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], t, size=9.5)
    doc.add_paragraph()


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def main():
    md = SRC.read_text(encoding="utf-8")
    lines = md.splitlines()
    doc = Document()
    setup(doc)
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i]); i += 1
            i += 1
            add_code(doc, "\n".join(block)); continue
        if re.fullmatch(r"-{3,}", line.strip()):
            i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            add_heading(doc, m.group(2).strip(), len(m.group(1))); i += 1; continue
        if line.strip().startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", lines[i + 1].strip()):
            rows = [split_row(line)]; i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            add_table(doc, rows); continue
        if re.match(r"^\s*[-*]\s+", line):
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                par = doc.add_paragraph(style="List Bullet")
                add_runs(par, re.sub(r"^\s*[-*]\s+", "", lines[i])); i += 1
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                par = doc.add_paragraph(style="List Number")
                add_runs(par, re.sub(r"^\s*\d+\.\s+", "", lines[i])); i += 1
            continue
        if not line.strip():
            i += 1; continue
        para = [line.strip()]; i += 1
        while (i < len(lines) and lines[i].strip()
               and not lines[i].strip().startswith(("|", "#", "```", "- ", "* "))
               and not re.match(r"^\s*\d+\.\s+", lines[i])
               and not re.fullmatch(r"-{3,}", lines[i].strip())):
            para.append(lines[i].strip()); i += 1
        par = doc.add_paragraph()
        add_runs(par, re.sub(r"\s+", " ", " ".join(para)).strip())
    doc.save(str(OUT))
    print(f"written: {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

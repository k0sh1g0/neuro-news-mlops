"""Генерация docs/RAZBOR_PROEKTA.docx из docs/RAZBOR_PROEKTA.md.

Мини-конвертер Markdown → DOCX (заголовки, абзацы, списки, таблицы,
код-блоки, жирный/курсив/инлайн-код). Требует python-docx (есть в .venv).

Запуск из корня:
    .venv\\Scripts\\python.exe scripts\\make_razbor_docx.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "RAZBOR_PROEKTA.md"
OUT = ROOT / "docs" / "RAZBOR_PROEKTA.docx"

from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

BODY_FONT = "Times New Roman"
CODE_FONT = "Consolas"
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)

INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")


def setup(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = BODY_FONT
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(1.5)


def add_runs(par, text: str, size: int | None = None, base_bold: bool = False) -> None:
    """Добавить в абзац текст с поддержкой **жирный**, *курсив*, `код`."""
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = CODE_FONT
            run.font.size = Pt((size or 12) - 2)
            run.element.rPr.rFonts.set(qn("w:eastAsia"), CODE_FONT)
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), "F1F5F9")
            run._element.get_or_add_rPr().append(shading)
            continue
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.italic = True
        else:
            run = par.add_run(part)
        if size:
            run.font.size = Pt(size)
        if base_bold:
            run.bold = True


def add_heading(doc: Document, text: str, level: int) -> None:
    heading = doc.add_heading("", level=level)
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            run = heading.add_run(part[1:-1])
            run.font.name = CODE_FONT
        elif part.startswith("**") and part.endswith("**"):
            run = heading.add_run(part[2:-2])
            run.font.name = BODY_FONT
            run.bold = True
        else:
            run = heading.add_run(part)
            run.font.name = BODY_FONT
        run.font.color.rgb = ACCENT
        run.font.size = Pt(20 if level == 1 else 15 if level == 2 else 13)
    if level == 1:
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_code(doc: Document, text: str) -> None:
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.5)
    par.paragraph_format.space_before = Pt(3)
    par.paragraph_format.space_after = Pt(7)
    par.paragraph_format.line_spacing = 1.0
    for i, line in enumerate(text.split("\n")):
        if i:
            par.add_run().add_break()
        run = par.add_run(line)
        run.font.name = CODE_FONT
        run.font.size = Pt(8.5)
        run.element.rPr.rFonts.set(qn("w:eastAsia"), CODE_FONT)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), "F1F5F9")
    par._p.get_or_add_pPr().append(shading)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    headers, body = rows[0], rows[1:]
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        par = hdr[i].paragraphs[0]
        run = par.add_run(text.replace("**", ""))
        run.bold = True
        run.font.size = Pt(10)
        run.font.name = BODY_FONT
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in body:
        cells = tbl.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            add_runs(par, value, size=10)
            for run in par.runs:
                if run.font.name != CODE_FONT:
                    run.font.name = BODY_FONT
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def is_table_sep(line: str) -> bool:
    return bool(re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", line.strip()))


def split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def join_lines(parts: list[str]) -> str:
    """Склеить перенесённые строки абзаца в одну."""
    out = ""
    for part in parts:
        part = part.strip()
        if not out:
            out = part
        else:
            out += " " + part
    return re.sub(r"\s+", " ", out).strip()


def convert(md: str) -> Document:
    doc = Document()
    setup(doc)
    lines = md.splitlines()
    i = 0
    first_heading = True
    while i < len(lines):
        line = lines[i]

        # код-блок
        if line.strip().startswith("```"):
            i += 1
            block: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            add_code(doc, "\n".join(block))
            continue

        # горизонтальная линия
        if re.fullmatch(r"-{3,}", line.strip()):
            i += 1
            continue

        # картинка (документация/скриншоты)
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line.strip())
        if m:
            caption, src = m.group(1), m.group(2)
            img_path = ROOT / src
            if img_path.exists():
                width = 16.5
                try:
                    from PIL import Image

                    w, h = Image.open(img_path).size
                    if h / max(w, 1) > 0.62:  # высокие скриншоты (демо) — чуть уже
                        width = 14.0
                except Exception:  # noqa: BLE001
                    pass
                doc.add_picture(str(img_path), width=Cm(width))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                if caption:
                    cap = doc.add_paragraph()
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = cap.add_run(caption)
                    r.italic = True
                    r.font.size = Pt(10)
                    r.font.name = BODY_FONT
            i += 1
            continue

        # заголовок
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            add_heading(doc, m.group(2).strip(), level)
            first_heading = False
            i += 1
            continue

        # таблица
        if line.strip().startswith("|") and i + 1 < len(lines) and is_table_sep(lines[i + 1]):
            rows = [split_row(line)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            add_table(doc, rows)
            continue

        # маркированный список
        if re.match(r"^\s*[-*]\s+", line):
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item_lines = [re.sub(r"^\s*[-*]\s+", "", lines[i])]
                indent = len(lines[i]) - len(lines[i].lstrip())
                i += 1
                # продолжающие строки пункта (с отступом, не новый маркер)
                while (
                    i < len(lines)
                    and lines[i].strip()
                    and lines[i].startswith(" ")
                    and not re.match(r"^\s*[-*]\s+", lines[i])
                    and not re.match(r"^\s*\d+\.\s+", lines[i])
                ):
                    item_lines.append(lines[i].strip())
                    i += 1
                style = "List Bullet 2" if indent >= 2 else "List Bullet"
                par = doc.add_paragraph(style=style)
                add_runs(par, join_lines(item_lines))
            continue

        # нумерованный список
        if re.match(r"^\s*\d+\.\s+", line):
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_lines = [re.sub(r"^\s*\d+\.\s+", "", lines[i])]
                indent = len(lines[i]) - len(lines[i].lstrip())
                i += 1
                while (
                    i < len(lines)
                    and lines[i].strip()
                    and lines[i].startswith(" ")
                    and not re.match(r"^\s*[-*]\s+", lines[i])
                    and not re.match(r"^\s*\d+\.\s+", lines[i])
                ):
                    item_lines.append(lines[i].strip())
                    i += 1
                style = "List Number 2" if indent >= 2 else "List Number"
                par = doc.add_paragraph(style=style)
                add_runs(par, join_lines(item_lines))
            continue

        # цитата (> ...) — как обычный абзац без маркера
        if line.lstrip().startswith("> "):
            quote_lines = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                quote_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.6)
            add_runs(par, join_lines(quote_lines))
            for run in par.runs:
                run.italic = True
            continue

        # пустая строка
        if not line.strip():
            i += 1
            continue

        # абзац (склеиваем соседние строки до пустой/специальной строки)
        para_lines = [line.strip()]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("|", "#", "```", "- ", "* ", "> ", "!["))
            and not re.match(r"^\s*\d+\.\s+", lines[i])
            and not re.fullmatch(r"-{3,}", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(par, join_lines(para_lines))

    return doc


def main() -> None:
    md = SRC.read_text(encoding="utf-8")
    doc = convert(md)
    doc.save(OUT)
    size = OUT.stat().st_size
    print(f"written: {OUT} ({size} bytes)")


if __name__ == "__main__":
    main()

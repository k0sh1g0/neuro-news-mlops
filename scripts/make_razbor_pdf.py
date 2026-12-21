"""Печать docs/RAZBOR_PROEKTA.md в PDF через PyMuPDF (без Word/LibreOffice).

Поддерживает: заголовки, абзацы с **жирным** / *курсивом* / `кодом`,
списки (маркированные и нумерованные), таблицы, код-блоки, картинки.
Кириллица — встроенные шрифты Windows (Arial, Consolas).

Запуск из корня:
    python scripts/make_razbor_pdf.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "OTCHET_PROEKTA.md"
OUT = ROOT / "docs" / "OTCHET_PROEKTA.pdf"

import fitz  # noqa: E402
from PIL import ImageFont  # noqa: E402

FONTS_DIR = Path(r"C:\Windows\Fonts")
FONT_FILES = {
    "regular": FONTS_DIR / "arial.ttf",
    "bold": FONTS_DIR / "arialbd.ttf",
    "italic": FONTS_DIR / "ariali.ttf",
    "mono": FONTS_DIR / "consola.ttf",
}
FONT_NAMES = {"regular": "reg", "bold": "bold", "italic": "ital", "mono": "mono"}
_font_cache: dict[str, ImageFont.FreeTypeFont] = {}

PAGE_W, PAGE_H = 595.0, 842.0
M_LEFT, M_RIGHT, M_TOP, M_BOTTOM = 56.0, 46.0, 52.0, 52.0
CONTENT_W = PAGE_W - M_LEFT - M_RIGHT

TEXT = (0.10, 0.13, 0.18)
ACCENT = (0.12, 0.23, 0.37)
MUTED = (0.40, 0.45, 0.52)
CODE_COLOR = (0.12, 0.16, 0.22)
BG = (0.945, 0.96, 0.972)
GRID = (0.62, 0.66, 0.72)

BODY_SIZE = 10.0
BODY_LEAD = 13.6
CODE_SIZE = 7.9
CODE_LEAD = 10.2
CELL_SIZE = 8.3
CELL_LEAD = 10.6

INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")


def font(kind: str, size: float) -> ImageFont.FreeTypeFont:
    key = f"{kind}:{size}"
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(FONT_FILES[kind]), int(round(size * 4)))
    return _font_cache[key]


def text_w(s: str, kind: str = "regular", size: float = BODY_SIZE) -> float:
    return font(kind, size).getlength(s) / 4.0


def wrap_text(s: str, w: float, kind: str = "regular", size: float = BODY_SIZE) -> list[str]:
    """Перенос по словам; слишком длинное слово режется по символам."""
    if not s:
        return [""]
    words = s.split(" ")
    lines: list[str] = []
    cur = ""
    for word in words:
        probe = word if not cur else cur + " " + word
        if text_w(probe, kind, size) <= w:
            cur = probe
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if text_w(word, kind, size) <= w:
            cur = word
        else:
            for ch in word:
                if text_w(cur + ch, kind, size) <= w:
                    cur += ch
                else:
                    lines.append(cur)
                    cur = ch
    if cur:
        lines.append(cur)
    return lines


class MdPdf:
    def __init__(self) -> None:
        self.doc = fitz.open()
        self.page = None
        self.y = M_TOP
        self.new_page()

    def new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        for kind, name in FONT_NAMES.items():
            self.page.insert_font(fontname=name, fontfile=str(FONT_FILES[kind]))
        self.y = M_TOP

    def ensure(self, h: float) -> None:
        if self.y + h > PAGE_H - M_BOTTOM:
            self.new_page()

    def draw_line(self, x: float, baseline: float, text: str, kind: str, size: float, color=TEXT) -> float:
        self.page.insert_text((x, baseline), text, fontname=FONT_NAMES[kind], fontsize=size, color=color)
        return text_w(text, kind, size)

    def rich_lines(self, segments: list[tuple[str, str, float, tuple]], width: float,
                   first_prefix: str = "", indent: float = 0.0, space_after: float = 5.0) -> None:
        words: list[tuple[str, str, float, tuple]] = []
        for seg_text, kind, size, color in segments:
            for tok in re.split(r"( +)", seg_text):
                if tok != "":
                    words.append((tok, kind, size, color))
        lines: list[list[tuple[str, str, float, tuple]]] = [[]]
        cur_w = 0.0
        prefix_w = text_w(first_prefix, "regular", BODY_SIZE) if first_prefix else 0.0
        avail_first = width - prefix_w - indent
        avail_other = width - indent
        avail = avail_first
        for tok, kind, size, color in words:
            tw = text_w(tok, kind, size)
            if tok.isspace():
                if lines[-1]:
                    lines[-1].append((tok, kind, size, color))
                    cur_w += tw
                continue
            if cur_w + tw > avail and lines[-1]:
                while lines[-1] and lines[-1][-1][0].isspace():
                    cur_w -= text_w(lines[-1][-1][0], lines[-1][-1][1], lines[-1][-1][2])
                    lines[-1].pop()
                lines.append([])
                cur_w = 0.0
                avail = avail_other
            lines[-1].append((tok, kind, size, color))
            cur_w += tw

        for idx, line_words in enumerate(lines):
            self.ensure(BODY_LEAD)
            x = M_LEFT + indent
            if idx == 0 and first_prefix:
                self.draw_line(M_LEFT + indent, self.y + BODY_SIZE, first_prefix, "regular", BODY_SIZE)
                x += prefix_w
            for tok, kind, size, color in line_words:
                if tok.isspace():
                    x += text_w(tok, kind, size)
                    continue
                x += self.draw_line(x, self.y + size, tok, kind, size, color)
            self.y += BODY_LEAD
        self.y += space_after

    def paragraph(self, segments: list[tuple[str, str, float, tuple]], prefix: str = "",
                  indent: float = 0.0, space_after: float = 5.0) -> None:
        self.rich_lines(segments, CONTENT_W, first_prefix=prefix, indent=indent, space_after=space_after)

    def heading(self, text: str, level: int) -> None:
        text = text.replace("`", "")
        size, lead, before, after = {1: (17.0, 21.0, 0.0, 10.0), 2: (13.0, 16.5, 12.0, 5.0),
                                      3: (11.0, 14.0, 9.0, 3.5)}.get(level, (10.5, 13.5, 8.0, 3.0))
        self.ensure(before + lead * 2 + after)
        self.y += before
        for ln in wrap_text(text, CONTENT_W - 20, "bold", size):
            self.ensure(lead)
            x = (PAGE_W - text_w(ln, "bold", size)) / 2 if level == 1 else M_LEFT
            self.draw_line(x, self.y + size, ln, "bold", size, ACCENT)
            self.y += lead
        self.y += after

    def code_block(self, text: str) -> None:
        lines: list[str] = []
        for raw in text.replace("\t", "    ").split("\n"):
            raw = raw.rstrip()
            if not raw:
                lines.append("")
                continue
            if text_w(raw, "mono", CODE_SIZE) <= CONTENT_W - 14:
                lines.append(raw)
            else:
                cur = ""
                for ch in raw:
                    if text_w(cur + ch, "mono", CODE_SIZE) <= CONTENT_W - 14:
                        cur += ch
                    else:
                        lines.append(cur)
                        cur = ch
                if cur:
                    lines.append(cur)
        self.ensure(CODE_LEAD * 2 + 10)
        self.y += 3
        for ln in lines:
            if self.y + CODE_LEAD > PAGE_H - M_BOTTOM:
                self.new_page()
            self.page.draw_rect(fitz.Rect(M_LEFT, self.y, M_LEFT + CONTENT_W, self.y + CODE_LEAD),
                                color=None, fill=BG)
            if ln:
                self.draw_line(M_LEFT + 7, self.y + CODE_SIZE + 0.8, ln, "mono", CODE_SIZE, CODE_COLOR)
            self.y += CODE_LEAD
        self.y += 8

    def table(self, rows: list[list[str]]) -> None:
        # единые ширины столбцов на весь документ (из таблицы со статусами и др.),
        # чтобы узкие колонки не рвали слова; лишнее уходит описательному столбцу
        headers = [h.replace("**", "").replace("`", "") for h in rows[0]]
        body = [[c.replace("**", "").replace("`", "") for c in r] for r in rows[1:]]
        ncol = len(headers)
        lens = [max(6, max(len(headers[c]), *(len(r[c]) for r in body)) ** 0.9) for c in range(ncol)]
        total = sum(lens) or 1
        widths = [CONTENT_W * l / total for l in lens]
        # слово «low_relevance» реально рисуется шириной 53pt (проверено по PDF):
        # берём запас +16pt, иначе столбец 64pt рвёт его на «low_relevanc / e»
        word_w = [max((text_w(w, "regular", CELL_SIZE) for w in " ".join([headers[c]] + [r[c] for r in body]).split()),
                      default=0.0) + 16 for c in range(ncol)]
        # минимальная ширина столбца — самое длинное слово + отступы (но не больше 40% таблицы);
        # излишек забираем у самого широкого столбца, не масштабируя узкие (иначе снова рвём слова)
        for c in range(ncol):
            need = min(word_w[c], CONTENT_W * 0.4)
            if widths[c] < need:
                take = need - widths[c]
                donor = max(range(ncol), key=lambda k: widths[k] - word_w[k])
                if widths[donor] - take > 30:
                    widths[donor] -= take
                    widths[c] = need
        scale = CONTENT_W / sum(widths)
        widths = [w * scale for w in widths]

        # чтобы узкий столбец не рвал слово «low_relevance» на две строки:
        # обычный перенос (с пробелами) + для очень длинных слов режем по дефису
        def layout(row: list[str], kind: str) -> list[list[str]]:
            return [wrap_text(row[c], widths[c] - 8, kind, CELL_SIZE) for c in range(ncol)]

        def row_h(cells: list[list[str]]) -> float:
            return max(len(cl) for cl in cells) * CELL_LEAD + 5

        def draw_row(row: list[str], kind: str, fill) -> None:
            cells = layout(row, kind)
            h = row_h(cells)
            self.page.draw_rect(fitz.Rect(M_LEFT, self.y, M_LEFT + CONTENT_W, self.y + h),
                                color=None, fill=fill)
            x = M_LEFT
            for c, cl in enumerate(cells):
                for j, ln in enumerate(cl):
                    self.draw_line(x + 4, self.y + 3 + j * CELL_LEAD + CELL_SIZE, ln, kind, CELL_SIZE,
                                   (1, 1, 1) if fill == ACCENT else TEXT)
                x += widths[c]
            self.page.draw_line(fitz.Point(M_LEFT, self.y + h), fitz.Point(M_LEFT + CONTENT_W, self.y + h),
                                color=GRID, width=0.4)
            xx = M_LEFT
            for w in widths:
                self.page.draw_line(fitz.Point(xx, self.y), fitz.Point(xx, self.y + h), color=GRID, width=0.4)
                xx += w
            self.page.draw_line(fitz.Point(M_LEFT + CONTENT_W, self.y), fitz.Point(M_LEFT + CONTENT_W, self.y + h),
                                color=GRID, width=0.4)
            self.y += h

        # печать с готовыми ширинами (повторяется при переносе таблицы на новую страницу)
        self.ensure(row_h(layout(headers, "bold")) + 30)
        self.page.draw_line(fitz.Point(M_LEFT, self.y), fitz.Point(M_LEFT + CONTENT_W, self.y),
                            color=GRID, width=0.4)
        draw_row(headers, "bold", ACCENT)
        for ri, row in enumerate(body):
            need = row_h(layout(row, "regular"))
            if self.y + need > PAGE_H - M_BOTTOM:
                self.new_page()
                draw_row(headers, "bold", ACCENT)
            draw_row(row, "regular", BG if ri % 2 else (1, 1, 1))
        self.y += 8

    def image(self, path: Path, caption: str) -> None:
        if not path.exists():
            return
        # сжимаем скриншот до ширины ~1100 px и JPEG-качества (белый фон под PNG-альфой)
        from io import BytesIO

        from PIL import Image as PILImage

        pil = PILImage.open(path).convert("RGB")
        max_w = 1100
        if pil.width > max_w:
            pil = pil.resize((max_w, int(pil.height * max_w / pil.width)), PILImage.LANCZOS)
        buf = BytesIO()
        pil.save(buf, format="JPEG", quality=82, optimize=True)
        jpeg_bytes = buf.getvalue()
        ratio = pil.height / max(pil.width, 1)
        width = CONTENT_W * (0.82 if ratio > 0.55 else 1.0)
        height = width * ratio
        max_h = PAGE_H - M_TOP - M_BOTTOM - 20
        if height > max_h:
            height = max_h
            width = height / ratio
        self.ensure(height + (16 if caption else 6) + 4)
        x = M_LEFT + (CONTENT_W - width) / 2
        self.page.insert_image(fitz.Rect(x, self.y, x + width, self.y + height), stream=jpeg_bytes)
        self.y += height + 4
        if caption:
            for ln in wrap_text(caption, CONTENT_W - 40, "italic", 8.6):
                self.ensure(11)
                self.draw_line((PAGE_W - text_w(ln, "italic", 8.6)) / 2, self.y + 8.0, ln, "italic", 8.6, MUTED)
                self.y += 11
        self.y += 7

    def finish(self, path: Path) -> int:
        total = self.doc.page_count
        for idx, page in enumerate(self.doc, 1):
            label = f"Отчёт о проекте — стр. {idx} из {total}"
            w = text_w(label, "regular", 8.0)
            page.insert_text(((PAGE_W - w) / 2, PAGE_H - 28), label, fontname=FONT_NAMES["regular"],
                             fontsize=8.0, color=MUTED)
        self.doc.subset_fonts()
        self.doc.save(str(path), garbage=4, deflate=True, deflate_images=True, deflate_fonts=True)
        self.doc.close()
        return total


def inline_segments(text: str, base_size: float = BODY_SIZE) -> list[tuple[str, str, float, tuple]]:
    segs: list[tuple[str, str, float, tuple]] = []
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            segs.append((part[2:-2], "bold", base_size, TEXT))
        elif part.startswith("`") and part.endswith("`"):
            segs.append((part[1:-1], "mono", base_size - 1.2, CODE_COLOR))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            segs.append((part[1:-1], "italic", base_size, TEXT))
        else:
            segs.append((part, "regular", base_size, TEXT))
    return segs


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
    return re.sub(r"\s+", " ", " ".join(p.strip() for p in parts)).strip()


def convert(md: str, pdf: MdPdf) -> None:
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            pdf.code_block("\n".join(block))
            continue

        if re.fullmatch(r"-{3,}", line.strip()):
            i += 1
            continue

        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line.strip())
        if m:
            pdf.image(ROOT / m.group(2), m.group(1))
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            pdf.heading(m.group(2).strip(), len(m.group(1)))
            i += 1
            continue

        if line.strip().startswith("|") and i + 1 < len(lines) and is_table_sep(lines[i + 1]):
            rows = [split_row(line)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            pdf.table(rows)
            continue

        if line.lstrip().startswith("> "):
            q = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                q.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            segs = inline_segments(join_lines(q))
            pdf.paragraph([(t, "italic", s, TEXT) for t, _, s, _ in segs], space_after=6)
            continue

        if re.match(r"^\s*[-*]\s+", line):
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item = [re.sub(r"^\s*[-*]\s+", "", lines[i])]
                i += 1
                while (i < len(lines) and lines[i].strip() and lines[i].startswith(" ")
                       and not re.match(r"^\s*[-*]\s+", lines[i])
                       and not re.match(r"^\s*\d+\.\s+", lines[i])):
                    item.append(lines[i].strip())
                    i += 1
                pdf.paragraph(inline_segments(join_lines(item)), prefix="• ", indent=14.0, space_after=2.5)
            continue

        if re.match(r"^\s*\d+\.\s+", line):
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                num = re.match(r"^\s*(\d+)\.", lines[i]).group(1)
                item = [re.sub(r"^\s*\d+\.\s+", "", lines[i])]
                i += 1
                while (i < len(lines) and lines[i].strip() and lines[i].startswith(" ")
                       and not re.match(r"^\s*[-*]\s+", lines[i])
                       and not re.match(r"^\s*\d+\.\s+", lines[i])):
                    item.append(lines[i].strip())
                    i += 1
                pdf.paragraph(inline_segments(join_lines(item)), prefix=f"{num}. ", indent=18.0, space_after=2.5)
            continue

        if not line.strip():
            i += 1
            continue

        para = [line.strip()]
        i += 1
        while (i < len(lines) and lines[i].strip()
               and not lines[i].strip().startswith(("|", "#", "```", "- ", "* ", "> ", "!["))
               and not re.match(r"^\s*\d+\.\s+", lines[i])
               and not re.fullmatch(r"-{3,}", lines[i].strip())):
            para.append(lines[i].strip())
            i += 1
        pdf.paragraph(inline_segments(join_lines(para)), space_after=6.0)


def main() -> None:
    md = SRC.read_text(encoding="utf-8")
    pdf = MdPdf()
    convert(md, pdf)
    pages = pdf.finish(OUT)
    print(f"written: {OUT} ({OUT.stat().st_size} bytes, {pages} стр.)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

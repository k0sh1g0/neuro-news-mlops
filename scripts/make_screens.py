"""Скриншоты консольных прогонов → docs/img/cli_*.png (для отчёта/разбора).

Запускает реальные команды проекта, сохраняет вывод в PNG (как скриншот терминала:
тёмный фон, моноширинный шрифт). Потом скриншоты подключаются в
docs/RAZBOR_PROEKTA.docx через scripts/make_razbor_docx.py.

Запуск из корня (нужны matplotlib и PIL):
    python scripts/make_screens.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
IMG = ROOT / "docs" / "img"

BG = "#0f172a"
FG = "#e2e8f0"
PROMPT = "#7dd3fc"
MUTED = "#94a3b8"
WARN = "#fbbf24"
OK = "#86efac"

SHOTS = [
    ("cli_ask_ok", "RAG: ответ по свежим новостям (5 источников)", ["-m", "src.news_assistant", "ask", "что там по спорту за три дня", "--no-llm"], 80),
    ("cli_ask_news", "RAG: вопрос без рубрики → эмбеддинги", ["-m", "src.news_assistant", "ask", "какие новости про Трампа", "--no-llm"], 80),
    ("cli_ask_refuse", "RAG: честный отказ + список возможностей", ["-m", "src.news_assistant", "ask", "какая завтра погода в Москве", "--no-llm"], 80),
    ("cli_timeline", "Функция 2: хронология по дням", ["-m", "src.news_assistant", "timeline", "--rubric", "sport", "--days", "3", "--limit", "12"], 80),
    ("cli_digest", "Функция 3: дайджест по рубрике", ["-m", "src.news_assistant", "digest", "--rubric", "science", "--days", "3", "--limit", "4"], 80),
    ("cli_compare", "Функция 4: сравнение двух рубрик", ["-m", "src.news_assistant", "compare", "sport", "science"], 80),
    ("cli_stats", "Функция 5: статистика базы", ["-m", "src.news_assistant", "stats", "--days", "3"], 80),
    ("cli_demo", "Агенты на MockLLM (без Ollama): три реализации", ["scripts/demo_offline.py"], 100),
]


def run_cli(args: list[str]) -> tuple[str, str]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [str(PY), *args], cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=900, env=env,
    )
    return (proc.stdout or ""), (proc.stderr or "")


def clean_output(out: str, err: str) -> tuple[list[str], list[str]]:
    """Вернуть (строки вывода, строки предупреждений для отдельной плашки)."""
    warnings: list[str] = []
    raw = (out or "").replace("\r\n", "\n").replace("\r", "\n")
    out_lines = [ln.rstrip() for ln in raw.split("\n") if ln.strip()]
    # часть вывода (например, CAPABILITIES) печатается в stderr — забираем и его,
    # но без служебных строк библиотек
    skip = ("Определена рубрика", "INFO mlflow", "InconsistentVersionWarning",
            "warnings.warn", "UserWarning", "Traceback", "File \"", "warn(")
    tail: list[str] = []
    for ln in (err or "").replace("\r\n", "\n").split("\n"):
        s = ln.rstrip()
        if not s.strip() or any(k in s for k in skip):
            continue
        tail.append(s)
    # если в stderr контент (список возможностей) — добавляем после stdout
    if out_lines and any("Что умею" in t for t in tail):
        idx = next(i for i, t in enumerate(tail) if "Что умею" in t)
        out_lines.extend([""] + tail[idx:])
    return out_lines, warnings


def render(path: Path, title: str, command: str, out_lines: list[str], warn_lines: list[str], wrap_width: int = 100) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    rcParams["font.family"] = "DejaVu Sans Mono"

    wrapped: list[str] = []
    for ln in out_lines:
        wrapped.extend(textwrap.wrap(ln, width=wrap_width, subsequent_indent="      ") or [""])
    if warn_lines:
        wrapped.append("")
        for w in warn_lines[:3]:
            wrapped.append("! " + w[:100])
            if len(w) > 100:
                wrapped.append("  " + w[100:200])

    n_lines = len(wrapped) + 1
    fig_h = 0.50 + 0.165 * n_lines + 0.14
    fig = plt.figure(figsize=(11.5, fig_h), dpi=160)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # единицы: 1 = высота картинки; переводим пиксели в доли от fig_h
    px = 1 / (fig_h * 160)
    ax.text(0.025, 1 - 24 * px, title, color=FG, fontsize=11, fontweight="bold",
            transform=ax.transAxes, va="top", family="DejaVu Sans")
    ax.text(0.025, 1 - 48 * px, "$ " + command, color=PROMPT, fontsize=8.2,
            transform=ax.transAxes, va="top")

    y = 1 - 74 * px
    step = 17 * px
    for ln in wrapped:
        color = FG
        if ln.startswith("!"):
            color = WARN
        elif "Источники" in ln or "Всего:" in ln:
            color = OK
        elif ln.startswith("$"):
            color = PROMPT
        ax.text(0.025, y, ln, color=color, fontsize=7.6, transform=ax.transAxes, va="top")
        y -= step

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG, bbox_inches=None)
    plt.close(fig)


def clean_output_demo(out: str, err: str) -> list[str]:
    """Вывод demo_offline.py: убираем строки [tool] (они дублируют ответ) и обрезаем ответ до 160 символов."""
    raw = (out or "").replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for ln in raw.split("\n"):
        if not ln.strip() or "[tool]" in ln:
            continue
        ln = re.sub(r"^(\s*answer=)(.{160}).*$", r"\1\2…", ln.rstrip())
        lines.append(ln)
    return lines


def main() -> None:
    for name, title, args, _width in SHOTS:
        out, err = run_cli(args)
        if name == "cli_demo":
            out_lines, warn_lines = clean_output_demo(out, err), []
        else:
            out_lines, warn_lines = clean_output(out, err)
        command = "python " + " ".join(
            a if " " not in a else f'"{a}"' for a in args
        )
        render(IMG / f"{name}.png", title, command, out_lines, warn_lines, wrap_width=88 if name == "cli_demo" else 100)
        print(f"  {name}.png  ({len(out_lines)} строк)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

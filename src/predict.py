"""Быстрый инференс своей нейросети из консоли.

    python -m src.predict "Учёные создали новый материал для аккумуляторов"
    python -m src.predict "текст1" "текст2"        # несколько текстов подряд
    Get-Content news.txt | python -m src.predict -  # текст из файла/пайпа

Модель — классификатор: она не отвечает на вопросы, а относит текст
к одной из шести рубрик и показывает уверенность.
"""
from __future__ import annotations

import json
import sys

from .config import RUBRIC_TITLES
from .tools import get_tools

BAR_WIDTH = 24
WARN_THRESHOLD = 0.50


def show(text: str, result: dict) -> None:
    label = result["label"]
    conf = result["confidence"]
    print(f"\nТекст: {text.strip()[:140]}")
    print(f"Тема:  {label} — {RUBRIC_TITLES.get(label, label)}")
    print(f"Топ-3 (уверенность):")
    for item in result["top3"]:
        filled = round(item["probability"] * BAR_WIDTH)
        bar = "#" * filled + "." * (BAR_WIDTH - filled)
        print(f"  {item['label']:10s} [{bar}] {item['probability']:6.2%}")
    if conf < WARN_THRESHOLD:
        print(
            "  ! уверенность ниже 50%: текст либо короткий, либо не про новости.\n"
            "    Модель всё равно выберет ближайшую рубрику — это нормальное\n"
            "    поведение классификатора, а не ошибка."
        )


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        raise SystemExit(1)

    if args == ["-"]:
        texts = [line.strip() for line in sys.stdin if line.strip()]
    else:
        texts = args

    tools = get_tools()
    for text in texts:
        show(text, json.loads(tools.classify_text(text)))


if __name__ == "__main__":
    main()

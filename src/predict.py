"""Быстрый инференс своей нейросети из консоли.

    python -m src.predict "Учёные создали новый материал для аккумуляторов"
"""
from __future__ import annotations

import sys

from .config import RUBRIC_TITLES
from .tools import get_tools


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    text = " ".join(sys.argv[1:])
    tools = get_tools()
    import json

    result = json.loads(tools.classify_text(text))
    print(f"Текст: {text[:120]}")
    print(f"Тема:  {result['label']} ({RUBRIC_TITLES.get(result['label'], result['label'])})")
    print(f"Уверенность: {result['confidence']:.2%}")
    print("Топ-3:")
    for item in result["top3"]:
        print(f"  {item['label']:10s} {item['probability']:.2%}")


if __name__ == "__main__":
    main()
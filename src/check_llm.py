"""Проверка подключения LLM: провайдер, модель и один живой запрос.

    python -m src.check_llm
"""
from __future__ import annotations

import os

from .llm import ChatAPILLM, MockLLM


def main() -> None:
    base_url = (os.getenv("LLM_BASE_URL") or os.getenv("OPENROUTER_BASE_URL") or "").strip()
    model = (os.getenv("LLM_MODEL") or os.getenv("OPENROUTER_MODEL") or "").strip()
    has_key = bool(
        os.getenv("LLM_API_KEY", "").strip() or os.getenv("OPENROUTER_API_KEY", "").strip()
    )

    print("Провайдер:", base_url or "OpenRouter (по умолчанию)")
    print("Модель:   ", model or "автовыбор")
    print("Ключ:     ", "есть" if has_key else "нет (будет MockLLM)")

    if not has_key and "127.0.0.1" not in base_url:
        print("\nMockLLM работает офлайн. Чтобы подключить DeepSeek — см. .env.example.")
        llm = MockLLM()
    else:
        llm = ChatAPILLM(model=model or None)
        print("Итоговая модель:", llm.model)

    print("\nЗапрос: 'Ответь одним словом: работает?'")
    try:
        answer = llm.ask("Ответь одним словом: работает?")
        print("Ответ:  ", answer.strip()[:200] or "(пусто)")
        print("\nOK: подключение работает.")
    except Exception as exc:  # noqa: BLE001
        print("\nОШИБКА:", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

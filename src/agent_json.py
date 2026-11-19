"""Реализация №2: агент на JSON-протоколе.

Работает с любой LLM: модель обязана вернуть только JSON вида
{"action": "...", "input": "...", "answer": "..."}.
Плюс обязательный этап extract_json, потому что модель может
обернуть JSON в текст или ```json-блок.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .llm import get_llm
from .tools import TOOLS, run_tool_json

SYSTEM_PROMPT = (
    "Ты агент с инструментами: classify_text(input), search_news(input), news_stats(input).\n"
    "На каждом шаге верни ТОЛЬКО JSON без пояснений и без markdown:\n"
    '{"action":"classify_text|search_news|news_stats|final","input":"...","answer":"..."}\n'
    "Для action=final заполни answer, для остальных — input.\n"
    "Используй инструменты, пока не соберёшь ответ. Максимум 6 шагов."
)

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict:
    """Вытащить JSON-объект из ответа модели (может быть в ```json или с текстом вокруг)."""
    match = JSON_RE.search(text or "")
    if not match:
        raise ValueError("В ответе модели нет JSON")
    return json.loads(match.group(0))


def run_agent_json(
    user_query: str,
    max_steps: int = 6,
    llm=None,
    verbose: bool = True,
) -> dict[str, Any]:
    llm = llm or get_llm()
    history = f"""Вопрос: {user_query}\nДоступные инструменты: {list(TOOLS)}\n"""
    steps: list[dict] = []

    for step_num in range(1, max_steps + 1):
        raw = llm.ask(f"{SYSTEM_PROMPT}\n\n{history}")
        if verbose:
            print(f"[json][step {step_num}] raw={raw[:200]!r}")

        try:
            payload = extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            history += f"Ошибка: ответ не парсится как JSON ({exc}). Верни чистый JSON.\n"
            continue

        action = str(payload.get("action", "")).strip().lower()
        input_value = str(payload.get("input", "") or "")

        if action == "final":
            answer = str(payload.get("answer") or "Модель не дала ответ")
            return {"answer": answer, "steps": steps, "implementation": "json"}

        result = run_tool_json(action, input_value)
        if verbose:
            print(f"[json][step {step_num}] action={action} input={input_value[:80]!r}")
        steps.append({"step": step_num, "tool": action, "args": {"input": input_value},
                      "result": result})
        history += f"Действие: {action}({input_value}) -> {result}\n"

    return {
        "answer": "Не удалось получить ответ за отведённое число шагов.",
        "steps": steps,
        "implementation": "json",
    }


if __name__ == "__main__":
    question = "Определи тему новости «Сборная России победила в матче по хоккею» и найди похожие новости."
    print(json.dumps(run_agent_json(question), ensure_ascii=False, indent=2))

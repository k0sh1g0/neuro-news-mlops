"""Реализация №1: агент на native tool calling.

Модель сама возвращает структурированный tool_call, а мы выполняем функции
и возвращаем результат. Это «ручной цикл» из методички.
"""
from __future__ import annotations

import json
from typing import Any

from .llm import get_llm
from .tools import TOOL_SCHEMAS, run_tool

SYSTEM_PROMPT = (
    "Ты аналитик новостного корпуса. У тебя есть инструменты: "
    "classify_text (своя нейросеть определяет тему текста), "
    "search_news (поиск похожих новостей в базе), "
    "news_stats (статистика по темам), "
    "ask_news (RAG-ответ по свежим новостям за последние дни), "
    "get_timeline (хронология свежих новостей по дням), "
    "topic_digest (дайджест по рубрике), "
    "compare_topics (сравнить две рубрики), "
    "news_db_stats (что есть в базе свежих новостей). "
    "Сначала собери данные инструментами, затем дай короткий финальный ответ "
    "на русском языке с опорой на результаты. Если инструмент вернул no_data "
    "или low_relevance — честно скажи, что информации нет, и предложи переформулировать вопрос. "
    "Максимум 6 шагов."
)


def run_agent_native(
    user_query: str,
    max_iterations: int = 6,
    llm=None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Агент с tool_calls. Возвращает {'answer': str, 'steps': [...]}."""
    llm = llm or get_llm()
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]
    steps: list[dict] = []

    for step in range(1, max_iterations + 1):
        response = llm.chat(messages, tools=TOOL_SCHEMAS)

        if not response.tool_calls:
            answer = response.content or "Модель не дала ответ."
            if verbose:
                print(f"[native][step {step}] финальный ответ")
            return {"answer": answer, "steps": steps, "implementation": "native"}

        messages.append(response.to_assistant_message())
        for call in response.tool_calls:
            result = run_tool(call.name, call.arguments, verbose=verbose)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result}
            )
            steps.append({"step": step, "tool": call.name, "args": call.arguments, "result": result})
            if verbose:
                print(f"[native][step {step}] tool={call.name} args={call.arguments}")

    return {
        "answer": "Не удалось получить ответ за отведённое число шагов.",
        "steps": steps,
        "implementation": "native",
    }


if __name__ == "__main__":
    question = "Определи тему новости «Сборная России победила в матче по хоккею» и найди похожие новости."
    print(json.dumps(run_agent_native(question), ensure_ascii=False, indent=2))

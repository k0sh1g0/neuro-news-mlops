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
    "Ты ассистент с инструментами.\n"
    "- classify_text: определяет тему новости (input — текст новости);\n"
    "- search_news: ищет похожие новости в базе (input — поисковый запрос);\n"
    "- news_stats: статистика по темам датасета (input — тема или пустая строка);\n"
    "- ask_news: RAG-ответ по свежим новостям за последние дни (input — вопрос пользователя);\n"
    "- get_timeline: хронология свежих новостей по дням (input — рубрика или пусто);\n"
    "- topic_digest: дайджест по рубрике (input — рубрика или пусто);\n"
    "- compare_topics: сравнить две рубрики (input — «sport science»);\n"
    "- news_db_stats: что есть в базе свежих новостей (input — пустая строка).\n"
    "\n"
    "Верни РОВНО ОДИН JSON-объект и остановись. Не пиши план заранее, "
    "не выводи несколько JSON подряд, не добавляй пояснений и markdown.\n"
    'Нужен инструмент: {"action": "имя_инструмента", "input": "аргумент"}\n'
    'Готов финальный ответ: {"action": "final", "answer": "ответ"}\n'
    "В поле answer — 1–2 предложения по-русски. Если инструмент вернул no_data или "
    "low_relevance — честно скажи, что информации нет, и предложи переформулировать вопрос.\n"
    "\n"
    'Пример. Вопрос: «Определи тему новости про хоккей и найди похожие».\n'
    'Ответ на первом шаге: {"action": "classify_text", "input": "новость про хоккей"}\n'
    "Дождись результата. Затем вызови следующий инструмент, и только потом — final.\n"
    "\n"
    "Не выдумывай результаты инструментов и не повторяй вызов с тем же аргументом.\n"
    "Максимум 6 шагов."
)

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
ALLOWED_ACTIONS = ", ".join([*TOOLS, "final"])
NEEDS_TOOLS = ("новост", "найди", "найти", "похож", "классифиц", "определи",
               "тем", "сколько", "статистик", "категор", "спорт", "наук", "политик",
               "эконом", "культур", "хронолог", "дайджест", "сравн", "что там")


def _needs_tools(query: str) -> bool:
    text = query.lower()
    return any(word in text for word in NEEDS_TOOLS)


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
    seen: list[str] = []
    repeats = 0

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
        if "|" in action:  # модель скопировала схему "a|b|c" — берём первое слово
            action = action.split("|", 1)[0].strip()
        input_value = str(payload.get("input", "") or "")

        if action == "final":
            if not steps and _needs_tools(user_query):
                history += (
                    "Нельзя отвечать final без вызова инструментов. "
                    "Сначала вызови подходящий инструмент и используй его результат.\n"
                )
                continue
            answer = str(payload.get("answer") or "Модель не дала ответ")
            return {"answer": answer, "steps": steps, "implementation": "json"}

        if action not in TOOLS:
            history += (
                f"Ошибка: неизвестное действие {action!r}. "
                f"Доступно только: {ALLOWED_ACTIONS}. Верни корректный JSON.\n"
            )
            continue

        key = f"{action}:{input_value}"
        if key in seen:
            repeats += 1
            history += (
                "Это действие с тем же аргументом уже выполнено, результат есть в истории. "
                "Не повторяй его — верни action=final с ответом.\n"
            )
            if repeats >= 2:
                break
        else:
            seen.append(key)

        result = run_tool_json(action, input_value)
        if verbose:
            print(f"[json][step {step_num}] action={action} input={input_value[:80]!r}")
        steps.append({"step": step_num, "tool": action, "args": {"input": input_value},
                      "result": result})
        # Длинные JSON-результаты раздувают промпт и замедляют локальные модели
        short_result = result if len(result) <= 400 else result[:400] + "…"
        history += f"Действие: {action}({input_value}) -> {short_result}\n"

    return {
        "answer": "Не удалось получить ответ за отведённое число шагов.",
        "steps": steps,
        "implementation": "json",
    }


if __name__ == "__main__":
    question = "Определи тему новости «Сборная России победила в матче по хоккею» и найди похожие новости."
    print(json.dumps(run_agent_json(question), ensure_ascii=False, indent=2))

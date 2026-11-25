"""Новостной ассистент: вопросы «что там по спорту/науке/политике за 3 дня».

Архитектура честная и простая:
  1. Сбор: RSS Lenta.ru -> SQLite (только последние N дней, по умолчанию 3).
  2. Поиск: фильтр по рубрике или TF-IDF по запросу.
  3. Ответ: LLM формулирует ответ, опираясь на найденные новости (без галлюцинаций,
     потому что новости поданы в промпт как контекст).

Классификатор здесь тоже работает: каждая новость размечена нашей нейросетью
`classify_text`, если хочется доверять модели, а не рубрике сайта.

Запуск:
    python -m src.news_assistant ingest            # скачать свежие новости
    python -m src.news_assistant stats             # что уже в базе
    python -m src.news_assistant ask "что там по спорту за три дня?"
    python -m src.news_assistant ask "покажи последние новости науки" --no-llm
"""
from __future__ import annotations

import argparse
import json
import sys

from .llm import MockLLM, get_llm
from .news_store import (
    DB_PATH,
    connect,
    ingest,
    query,
    search,
    stats,
)

RUBRIC_WORDS: dict[str, list[str]] = {
    "sport": ["спорт", "матч", "футбол", "хокке", "олимпи", "тренер", "игрок", "сборная", "побед"],
    "science": ["наук", "учён", "учен", "исследов", "космос", "медицин", "открыт", "учёные", "ученые"],
    "politics": ["политик", "власт", "президент", "правительств", "дум", "кремл", "министр", "выбор", "закон"],
    "economics": ["эконом", "ставк", "банк", "рубл", "доллар", "компан", "бизнес", "цен", "инфляц", "бюджет"],
    "culture": ["культур", "кино", "фильм", "музык", "театр", "выставк", "книг", "концерт"],
    "media": ["медиа", "телевид", "интернет", "соцсет", "издан", "журналист", "блогер"],
    "travel": ["путешеств", "туризм", "отдых", "курорт", "авиа", "билет", "поездк", "отель"],
}


def detect_rubric(question: str) -> str | None:
    q = question.lower()
    best, hits = None, 0
    for rubric, words in RUBRIC_WORDS.items():
        n = sum(1 for w in words if w in q)
        if n > hits:
            best, hits = rubric, n
    return best


def build_digest(items: list[dict], max_chars: int = 240) -> str:
    lines: list[str] = []
    for i, item in enumerate(items, start=1):
        lead = item["text"][:max_chars]
        lines.append(f"{i}. [{item['rubric']}, {item['day']}] {item['title']}\n   {lead}")
    return "\n".join(lines)


def make_prompt(question: str, digest: str, days: int) -> str:
    return (
        f"Ты новостной ассистент. Ниже заголовки и лиды новостей Lenta.ru за последние {days} дня.\n\n"
        f"Новости:\n{digest}\n\n"
        f"Вопрос: {question}\n\n"
        "Ответь 2–4 предложениями связного текста на русском, без нумерованных списков. "
        "Опирайся ТОЛЬКО на эти новости. Если нужной информации нет — скажи об этом прямо "
        "и не придумывай. В конце отдельной строкой перечисли номера использованных новостей "
        "в формате 'Источники: 1, 3'."
    )


def extractive_answer(question: str, items: list[dict], rubric: str | None, days: int) -> str:
    topic = f"тема: {rubric}" if rubric else "по твоему запросу"
    head = f"За последние {days} дня нашлось {len(items)} новостей ({topic})."
    bullets = "\n".join(f"  {i}. {it['title']} ({it['day']})" for i, it in enumerate(items, start=1))
    return f"{head}\n{bullets}\n\nЭто выжимка заголовков. Чтобы получить связный ответ, нужен доступ к LLM\n(см. docs/GUIDE.md, раздел «Агент»), но факты уже взяты из реальных новостей."


def ask(
    question: str,
    keep_days: int = 3,
    limit: int = 6,
    rubric: str | None = "auto",
    use_llm: bool = True,
    verbose: bool = True,
) -> dict:
    conn = connect()
    rubric = rubric or "auto"
    if rubric == "auto":
        rubric = detect_rubric(question)
        if verbose and rubric:
            print(f"Определена рубрика: {rubric}", file=sys.stderr)

    items = (
        query(conn, rubric=rubric, keep_days=keep_days, limit=limit)
        if rubric
        else search(conn, question, keep_days=keep_days, limit=limit)
    )

    if not items:
        return {
            "answer": f"За последние {keep_days} дня новостей по запросу нет. "
            f"Сначала выполни: python -m src.news_assistant ingest",
            "items": [],
            "rubric": rubric,
        }

    digest = build_digest(items)

    llm = get_llm()
    if use_llm and not isinstance(llm, MockLLM):
        answer = llm.ask(make_prompt(question, digest, keep_days)).strip()
    else:
        answer = extractive_answer(question, items, rubric, keep_days)

    return {"answer": answer, "items": items, "rubric": rubric, "digest": digest}


def cmd_ingest(args: argparse.Namespace) -> None:
    conn = connect()
    ingest(conn, keep_days=args.days)
    print("\nВ базе по рубрикам (последние", args.days, "дня):")
    for rubric, n in stats(conn, keep_days=args.days).items():
        print(f"  {rubric:10s} {n}")
    total = conn.execute("SELECT COUNT(*) AS n FROM news").fetchone()["n"]
    print(f"Всего записей в базе: {total} -> {DB_PATH}")


def cmd_stats(args: argparse.Namespace) -> None:
    conn = connect()
    table = stats(conn, keep_days=args.days)
    if not table:
        print(f"База пуста. Запусти: python -m src.news_assistant ingest --days {args.days}")
        return
    print(f"Новости за последние {args.days} дня по рубрикам:")
    for rubric, n in table.items():
        print(f"  {rubric:10s} {n}")
    print("\nПримеры последних:")
    for item in query(conn, keep_days=args.days, limit=5):
        print(f"  [{item['rubric']}, {item['day']}] {item['title']}")


def cmd_ask(args: argparse.Namespace) -> None:
    result = ask(
        args.question,
        keep_days=args.days,
        limit=args.limit,
        rubric=args.rubric,
        use_llm=not args.no_llm,
    )
    if args.show_sources:
        print(result["digest"])
        print()
    print(result["answer"])
    if result["items"]:
        print("\nСсылки:")
        for item in result["items"]:
            print(f"  [{item['rubric']}, {item['day']}] {item['title']}")
            print(f"    {item['url']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="скачать свежие новости в базу")
    p_ing.add_argument("--days", type=int, default=3, help="сколько дней хранить")
    p_ing.set_defaults(func=cmd_ingest)

    p_stat = sub.add_parser("stats", help="что уже в базе")
    p_stat.add_argument("--days", type=int, default=3)
    p_stat.set_defaults(func=cmd_stats)

    p_ask = sub.add_parser("ask", help="задать вопрос по свежим новостям")
    p_ask.add_argument("question", nargs="+")
    p_ask.add_argument("--days", type=int, default=3)
    p_ask.add_argument("--limit", type=int, default=6, help="сколько новостей дать в контекст")
    p_ask.add_argument("--rubric", default="auto", help="sport/science/politics/... или auto")
    p_ask.add_argument("--no-llm", action="store_true", help="только выжимка заголовков")
    p_ask.add_argument("--show-sources", action="store_true", help="показать найденные новости")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    if hasattr(args, "question") and args.command == "ask":
        args.question = " ".join(args.question)
    args.func(args)


if __name__ == "__main__":
    main()
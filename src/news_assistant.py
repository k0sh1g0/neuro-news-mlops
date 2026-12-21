"""Новостной ассистент: вопросы «что там по спорту/науке/политике за 3 дня».

Точка входа CLI. Вся логика RAG-ядра и функции ассистента живут в `rag.py`
(там же подробно описано, что такое RAG в этом проекте): сбор RSS → SQLite,
поиск с оценкой релевантности, проверка «есть ли чем отвечать», ответ LLM
по найденному контексту либо честное «не знаю» с описанием возможностей.

Запуск:
    python -m src.news_assistant ingest            # скачать свежие новости
    python -m src.news_assistant stats             # что уже в базе
    python -m src.news_assistant ask "что там по спорту за три дня?"
    python -m src.news_assistant ask "покажи последние новости науки" --no-llm
    python -m src.news_assistant timeline --rubric sport --days 3
    python -m src.news_assistant digest --rubric science
    python -m src.news_assistant compare sport science
"""
from __future__ import annotations

from .rag import (  # noqa: F401 - реэкспорт для обратной совместимости
    CAPABILITIES,
    RUBRIC_WORDS,
    RagResult,
    QuestionPlan,
    answer_question,
    ask,
    build_digest,
    build_timeline,
    compare_topics,
    detect_rubric,
    digest_by_topic,
    extractive_answer,
    get_stats,
    ingest_news,
    main,
    make_prompt,
    plan_question,
)

__all__ = [
    "CAPABILITIES",
    "RUBRIC_WORDS",
    "RagResult",
    "QuestionPlan",
    "answer_question",
    "ask",
    "build_digest",
    "build_timeline",
    "compare_topics",
    "detect_rubric",
    "digest_by_topic",
    "extractive_answer",
    "get_stats",
    "ingest_news",
    "main",
    "make_prompt",
    "plan_question",
]


if __name__ == "__main__":
    main()
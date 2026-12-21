"""Инструменты агента: своя нейросеть, поиск по корпусу, статистика и RAG по свежим новостям.

Базовые три инструмента (`classify_text`, `search_news`, `news_stats`) — это
ровно то, что требует задание №2. Дополнительно поверх `rag.py` добавлены
инструменты для свежих новостей: `ask_news`, `get_timeline`, `topic_digest`,
`compare_topics`, `news_db_stats`.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DATASET_PATH, MODELS_DIR
from .model import TopicMLP
from .rag import (
    answer_question,
    build_timeline,
    compare_topics,
    digest_by_topic,
    get_stats,
)

TOOL_INPUT_FIELD = {
    "classify_text": "text",
    "search_news": "query",
    "news_stats": "topic",
    "ask_news": "question",
    "get_timeline": "rubric",
    "topic_digest": "rubric",
    "compare_topics": "rubrics",
}


class NewsTools:
    """Ленивая загрузка локальных артефактов + простой TF-IDF retriever."""

    def __init__(self) -> None:
        cfg = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))
        self.labels: list[str] = json.loads(
            (MODELS_DIR / "labels.json").read_text(encoding="utf-8")
        )
        self.vectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
        self.model = TopicMLP(
            cfg["num_features"], cfg["hidden"], len(self.labels), cfg["dropout"]
        )
        self.model.load_state_dict(torch.load(MODELS_DIR / "model.pt", map_location="cpu"))
        self.model.eval()

        self.df = pd.read_csv(DATASET_PATH)
        self.retriever = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), min_df=1)
        self.doc_matrix = self.retriever.fit_transform(self.df["text"].astype(str))

    # --- инструмент 1: своя нейросеть ---
    def classify_text(self, text: str) -> str:
        """Определить тему новости с помощью обученной нейросети."""
        X = self.vectorizer.transform([text]).toarray().astype("float32")
        with torch.no_grad():
            probs = torch.softmax(self.model(torch.from_numpy(X)), dim=1).numpy()[0]
        order = probs.argsort()[::-1]
        result = {
            "label": self.labels[order[0]],
            "confidence": round(float(probs[order[0]]), 4),
            "top3": [
                {"label": self.labels[i], "probability": round(float(probs[i]), 4)}
                for i in order[:3]
            ],
        }
        return json.dumps(result, ensure_ascii=False)

    # --- инструмент 2: поиск по корпусу (RAG-lite) ---
    def search_news(self, query: str, k: int = 3) -> str:
        """Найти похожие новости в собранном датасете."""
        k = max(1, min(int(k), 10))
        q = self.retriever.transform([query])
        sims = cosine_similarity(q, self.doc_matrix)[0]
        top = np.argsort(sims)[::-1][:k]
        hits = [
            {
                "title": str(self.df.iloc[i]["text"])[:180],
                "label": str(self.df.iloc[i]["label"]),
                "similarity": round(float(sims[i]), 4),
            }
            for i in top
        ]
        return json.dumps({"query": query, "results": hits}, ensure_ascii=False)

    # --- инструмент 3: статистика по датасету ---
    def news_stats(self, topic: str | None = None) -> str:
        """Показать количество новостей по темам (или по одной теме)."""
        counts = self.df["label"].value_counts().to_dict()
        if topic:
            topic = topic.strip().lower()
            if topic not in counts:
                return json.dumps(
                    {"error": f"Неизвестная тема '{topic}'. Доступно: {sorted(counts)}"},
                    ensure_ascii=False,
                )
            share = counts[topic] / len(self.df)
            return json.dumps(
                {"topic": topic, "count": counts[topic], "share": round(share, 4),
                 "total": len(self.df)},
                ensure_ascii=False,
            )
        return json.dumps(
            {"total": len(self.df), "counts": counts}, ensure_ascii=False
        )


def _rag_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


@lru_cache(maxsize=1)
def get_tools() -> NewsTools:
    return NewsTools()


def tool_classify(text: str) -> str:
    """Определить тему новости обученной нейросетью.

    Используй, когда нужно понять, к какой рубрике относится текст.
    """
    return get_tools().classify_text(text)


def tool_search(query: str, k: int = 3) -> str:
    """Найти похожие новости в базе.

    Используй, когда нужны примеры или факты из корпуса новостей.
    """
    return get_tools().search_news(query, k)


def tool_stats(topic: str = "") -> str:
    """Посчитать новости по темам.

    Используй для вопросов «сколько новостей про ...».
    """
    return get_tools().news_stats(topic or None)


# --- инструменты поверх RAG-ядра (свежие новости за последние дни) ---

def tool_ask_news(question: str) -> str:
    """RAG-ответ на вопрос по свежим новостям (последние 3 дня) или честное «не знаю»."""
    result = answer_question(question, keep_days=None, limit=6, rubric="auto", use_llm=False, verbose=False)
    return _rag_json({
        "status": result.status,
        "rubric": result.rubric,
        "days": result.days,
        "answer": result.answer,
        "suggestions": result.suggestions,
        "items": [
            {"title": it["title"], "rubric": it["rubric"], "day": it["day"], "url": it["url"]}
            for it in result.items
        ],
    })


def tool_timeline(rubric: str = "", keep_days: int = 3, limit: int = 20) -> str:
    """Хронология событий по дням: новости, сгруппированные по дате."""
    result = build_timeline(rubric=rubric or None, keep_days=max(1, min(int(keep_days), 30)), limit=limit)
    return _rag_json({
        "status": result["status"],
        "rubric": result["rubric"],
        "days": result["days"],
        "groups": [
            {
                "day": g["day"],
                "count": g["count"],
                "titles": [it["title"] for it in g["items"]],
            }
            for g in result["groups"]
        ],
        "text": result["text"],
    })


def tool_digest(rubric: str = "", keep_days: int = 3, limit: int = 10) -> str:
    """Дайджест (топ новостей) по рубрике за последние дни."""
    result = digest_by_topic(rubric=rubric or None, keep_days=max(1, min(int(keep_days), 30)), limit=limit)
    return _rag_json({
        "status": result["status"],
        "rubric": result["rubric"],
        "days": result["days"],
        "titles": [it["title"] for it in result["items"]],
        "text": result["text"],
    })


def tool_compare(rubrics: str) -> str:
    """Сравнить две рубрики: «sport science» или «sport, science»."""
    parts = [p.strip() for p in rubrics.replace(",", " ").split() if p.strip()]
    if len(parts) < 2:
        return _rag_json({"error": "Укажи две рубрики, например: sport science"})
    result = compare_topics(parts[0], parts[1], keep_days=3)
    return _rag_json({
        "status": result["status"],
        "counts": result["counts"],
        "days": result["days"],
        "text": result["text"],
    })


def tool_news_db_stats(keep_days: int = 3) -> str:
    """Сколько свежих новостей и за какие даты есть в базе."""
    result = get_stats(keep_days=max(1, min(int(keep_days), 30)))
    return _rag_json({
        "status": result["status"],
        "days": result["days"],
        "counts": result["counts"],
        "dates": result["dates"],
        "text": result["text"],
    })


TOOLS = {
    "classify_text": tool_classify,
    "search_news": tool_search,
    "news_stats": tool_stats,
    "ask_news": tool_ask_news,
    "get_timeline": tool_timeline,
    "topic_digest": tool_digest,
    "compare_topics": tool_compare,
    "news_db_stats": tool_news_db_stats,
}

def _simple_schema(name: str, description: str, prop: str, prop_desc: str, default: str = "") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    prop: {"type": "string", "description": prop_desc, "default": default},
                },
                "required": [] if default != "" else [prop],
            },
        },
    }


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "classify_text",
            "description": (
                "Определить тему новости с помощью собственной обученной нейросети. "
                "Возвращает label, confidence и top3 вероятных класса."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Текст новости целиком"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": (
                "Найти похожие новости в локальной базе (TF-IDF retrieval). "
                "Используй для примеров и фактов из корпуса."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Поисковый запрос"},
                    "k": {"type": "integer", "description": "Сколько результатов, 1-10", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "news_stats",
            "description": (
                "Статистика датасета: сколько новостей по каждой теме. "
                "Можно передать конкретную тему, иначе вернёт всё распределение."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Тема (sport, science, culture, economics, media, travel) или пусто",
                        "default": "",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_news",
            "description": (
                "RAG-ответ на вопрос по СВЕЖИМ новостям Lenta.ru за последние дни. "
                "Возвращает status (ok / no_data / low_relevance), ответ, источники и подсказки. "
                "Если status не ok — так и скажи пользователю и предложи переформулировать вопрос."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Вопрос пользователя как есть"}
                },
                "required": ["question"],
            },
        },
    },
    _simple_schema(
        "get_timeline",
        "Хронология свежих новостей по дням. Верни события, сгруппированные по датам.",
        "rubric",
        "Рубрика: sport, science, politics, economics, culture, media, travel или пусто (все)",
    ),
    _simple_schema(
        "topic_digest",
        "Дайджест: самые свежие новости по рубрике за последние дни.",
        "rubric",
        "Рубрика: sport, science, politics, economics, culture, media, travel или пусто (все)",
    ),
    _simple_schema(
        "compare_topics",
        "Сравнить две рубрики по числу свежих новостей и заголовкам.",
        "rubrics",
        "Две рубрики через пробел или запятую, например: sport science",
    ),
    {
        "type": "function",
        "function": {
            "name": "news_db_stats",
            "description": "Статистика базы свежих новостей: сколько новостей по рубрикам и за какие даты.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def run_tool(name: str, args: dict, verbose: bool = True) -> str:
    """Безопасный вызов инструмента: ошибка возвращается строкой, а не исключением."""
    started = time.perf_counter()
    if name not in TOOLS:
        return f"Ошибка: неизвестный инструмент '{name}'. Доступны: {list(TOOLS)}."
    try:
        result = TOOLS[name](**args)
        status = "ok"
    except Exception as exc:  # noqa: BLE001 - агент должен уметь исправиться
        result = f"Ошибка инструмента {name}: {exc}"
        status = "error"
    if verbose:
        elapsed = (time.perf_counter() - started) * 1000
        print(f"    [tool] {name}({args}) -> {result[:120]}... ({status}, {elapsed:.0f} ms)")
    return result


def run_tool_json(name: str, input_value: str) -> str:
    """Вызов инструмента в JSON-подходе: аргумент — одна строка из поля input."""
    field = TOOL_INPUT_FIELD.get(name)
    if field is None:
        return f"Ошибка: неизвестный инструмент '{name}'. Доступны: {list(TOOLS)}."
    return run_tool(name, {field: input_value})
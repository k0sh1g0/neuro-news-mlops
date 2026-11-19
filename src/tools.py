"""Инструменты агента: своя нейросеть, поиск по корпусу и статистика.

Три инструмента — это ровно то, что требует задание №2.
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

TOOL_INPUT_FIELD = {
    "classify_text": "text",
    "search_news": "query",
    "news_stats": "topic",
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


TOOLS = {
    "classify_text": tool_classify,
    "search_news": tool_search,
    "news_stats": tool_stats,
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
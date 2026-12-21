"""Эмбеддинги и векторный поиск для RAG.

Два провайдера (выбираются автоматически по настройкам):

1. `ollama` — если в `.env` задан `EMBED_PROVIDER=ollama` или `LLM_BASE_URL`
   смотрит на локальную Ollama. Модель по умолчанию `nomic-embed-text`
   (переопределяется `EMBED_MODEL`). Запрос: POST {base}/api/embed
   (fallback: /api/embeddings — старый формат Ollama).
2. `hashing` — офлайн-фолбэк без сети: детерминированные хэш-эмбеддинги
   (feature hashing по словам и биграммам, размерность 512, L2-нормализация).
   Работает всегда — тесты, демо и ассистент не падают, если Ollama не запущена.

Векторный поиск: косинусное сходство (нормированные векторы → dot product)
через numpy или sklearn. При недоступности эмбеддингов `rag.py` откатывается
на TF-IDF (`news_store.search_scored`) — RAG продолжает работать.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from functools import lru_cache

import numpy as np

from .config import MODELS_DIR

EMBED_DIM = 512
LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0")
_TOKEN_RE = re.compile(r"[a-zа-я0-9]+")


# ------------------------------------------------------------------ base


class Embedder:
    """Базовый интерфейс: name, dim, embed(texts) -> np.ndarray (n, dim), L2-нормированные."""

    name: str = "base"
    dim: int = 0

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - интерфейс
        raise NotImplementedError

    @staticmethod
    def normalize(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def similarity(self, query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """Косинус между вектором запроса и матрицей документов (одномерный массив)."""
        q = self.normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        m = self.normalize(matrix)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        return (q @ m.T).reshape(-1)


# ------------------------------------------------------------------ hashing


class HashingEmbedder(Embedder):
    """Офлайн-эмбеддинги: feature hashing слов и биграмм (без модели и сети).

    Это не семантические эмбеддинги уровня нейросети, но:
      * детерминированные, быстрые, L2-нормированные;
      * устойчивы к порядку слов и форме (char-хэш слов + биграммы);
      * дают косинусное сходство, которое работает лучше TF-IDF в нашем RAG
        (нормировка по длине документа, нет «сырых» idf-выбросов).
    """

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.name = "hashing"
        self.dim = dim

    def _hash(self, token: str, sign_slot: int) -> tuple[int, float]:
        h = hashlib.md5(token.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if (h[4] % 2 == 0) else -1.0
        return idx, sign

    def embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = _TOKEN_RE.findall((text or "").lower().replace("ё", "е"))
        if not words:
            return vec
        # слова + биграммы соседних слов + «стем»-начало слова (4 буквы)
        features: list[tuple[str, float]] = []
        for w in words:
            if len(w) < 2:
                continue
            features.append((w, 1.0))
            features.append((w[:4], 0.5))
            if len(w) > 5:
                features.append((w[:6], 0.7))
        for a, b in zip(words, words[1:]):
            if len(a) >= 2 and len(b) >= 2:
                features.append((f"{a} {b}", 1.0))
        for tok, weight in features:
            idx, sign = self._hash(tok, 0)
            vec[idx] += sign * weight
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.normalize(np.stack([self.embed_one(t) for t in texts]))


# ------------------------------------------------------------------ ollama


def _ollama_base_url() -> str:
    base = (os.getenv("LLM_BASE_URL") or os.getenv("OPENROUTER_BASE_URL") or "").strip()
    if base:
        base = re.sub(r"/v1/?$", "", base.rstrip("/"))
    return base or "http://127.0.0.1:11434"


class OllamaEmbedder(Embedder):
    """Эмбеддинги через локальную Ollama (POST /api/embed, fallback /api/embeddings)."""

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: int = 120) -> None:
        self.model = model or os.getenv("EMBED_MODEL", "nomic-embed-text")
        self.base_url = (base_url or _ollama_base_url()).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{self.model}"
        self.dim = 0

    def _post(self, path: str, payload: dict) -> dict:
        import requests

        resp = requests.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _embed_one(self, text: str) -> list[float]:
        # новый API Ollama: /api/embed (batch)
        try:
            data = self._post("/api/embed", {"model": self.model, "input": text})
            vecs = data.get("embeddings") or data.get("embedding")
            if vecs:
                return vecs[0] if isinstance(vecs[0], list) else vecs
        except Exception:  # noqa: BLE001 - пробуем старый путь
            pass
        data = self._post("/api/embeddings", {"model": self.model, "prompt": text})
        return data["embedding"]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, max(self.dim, 1)), dtype=np.float32)
        # batch (/api/embed) — если поддерживается; иначе по одному
        try:
            data = self._post("/api/embed", {"model": self.model, "input": list(texts)})
            vecs = data.get("embeddings")
            if vecs:
                matrix = np.asarray(vecs, dtype=np.float32)
                self.dim = matrix.shape[1]
                return self.normalize(matrix)
        except Exception:  # noqa: BLE001
            pass
        matrix = np.asarray([self._embed_one(t) for t in texts], dtype=np.float32)
        self.dim = matrix.shape[1]
        return self.normalize(matrix)


# ------------------------------------------------------------------ выбор


def _provider_choice() -> str:
    """'ollama' | 'hashing' — из .env; по умолчанию ollama, если адрес локальный."""
    explicit = (os.getenv("EMBED_PROVIDER") or "").strip().lower()
    if explicit in ("hashing", "local", "offline", "none"):
        return "hashing"
    if explicit == "ollama":
        return "ollama"
    base = (os.getenv("LLM_BASE_URL") or "").strip()
    if any(h in base for h in LOCAL_HOSTS):
        return "ollama"
    return "hashing"


@lru_cache(maxsize=1)
def get_embedder():
    """Вернуть эмбеддер по настройкам окружения (без сетевой проверки)."""
    if _provider_choice() == "ollama":
        return OllamaEmbedder()
    return HashingEmbedder()


def is_ollama_available(embedder) -> bool:
    if not isinstance(embedder, OllamaEmbedder):
        return True
    try:
        vec = embedder.embed(["проверка"])
        return vec.shape[0] == 1
    except Exception:  # noqa: BLE001 - Ollama не запущена / модель не скачана
        return False


def embed_texts(texts: list[str], embedder=None) -> np.ndarray:
    embedder = embedder or get_embedder()
    return embedder.embed(texts)


def embed_query(text: str, embedder=None) -> np.ndarray:
    return embed_texts([text], embedder)[0]


def cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    return Embedder.normalize(query_vec.reshape(1, -1)) @ Embedder.normalize(matrix).T


# ------------------------------------------------------------------ кэш векторов


VECTORS_FILE = MODELS_DIR / "embeddings.npz"


def _fallback_embedder():
    """Офлайн-фолбэк, если выбранный провайдер эмбеддингов недоступен."""
    return HashingEmbedder()


def build_vector_index(conn, keep_days: int = 3, embedder=None) -> int:
    """Пересчитать эмбеддинги всех новостей в базе, сохранить в models/embeddings.npz.

    Если провайдер недоступен (например, Ollama не запущена) — откат на
    офлайн-хэш-эмбеддинги, чтобы индекс и поиск всё равно работали.
    """
    from .news_store import query as store_query

    embedder = embedder or get_embedder()
    docs = store_query(conn, keep_days=keep_days, limit=5000)
    if not docs:
        VECTORS_FILE.unlink(missing_ok=True)
        return 0
    texts = [f"{d['title']} {d['text']}" for d in docs]
    try:
        matrix = embedder.embed(texts)
    except Exception:  # noqa: BLE001 - провайдер недоступен → фолбэк
        embedder = _fallback_embedder()
        matrix = embedder.embed(texts)
    VECTORS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        VECTORS_FILE,
        vectors=matrix.astype(np.float32),
        ids=np.asarray([d["id"] for d in docs], dtype=np.int64),
        day=np.asarray([d["day"] for d in docs]),
        provider=np.asarray([embedder.name]),
    )
    return len(docs)


def get_index_embedder(embedder=None):
    """Эмбеддер, соответствующий сохранённому индексу (и его провайдер).

    Если в кэше лежат векторы ollama, а провайдер сейчас недоступен — берём
    его же (векторы должны быть в одном пространстве), а вызывающий код
    проверит доступность и откатится на TF-IDF.
    """
    embedder = embedder or get_embedder()
    saved = _saved_provider()
    if saved and saved != embedder.name:
        if saved.startswith("ollama:"):
            return OllamaEmbedder(model=saved.split(":", 1)[1])
        if saved == "hashing":
            return HashingEmbedder()
    return embedder


def _saved_provider() -> str:
    if not VECTORS_FILE.exists():
        return ""
    try:
        data = np.load(VECTORS_FILE, allow_pickle=False)
        return str(data["provider"][0]) if "provider" in data else ""
    except Exception:  # noqa: BLE001
        return ""


def load_vector_index(keep_days: int = 3) -> dict | None:
    """Загрузить кэш векторов (или None, если кэша нет/несовместим)."""
    if not VECTORS_FILE.exists():
        return None
    try:
        data = np.load(VECTORS_FILE, allow_pickle=False)
        days = [str(x) for x in data["day"]]
        from datetime import datetime, timedelta, timezone

        cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
        keep = np.asarray([d >= cutoff for d in days])
        if not keep.any():
            return None
        return {
            "ids": data["ids"][keep],
            "vectors": data["vectors"][keep],
            "day": np.asarray(days)[keep],
            "provider": str(data["provider"][0]) if "provider" in data else "",
        }
    except Exception:  # noqa: BLE001
        return None

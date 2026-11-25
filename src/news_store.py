"""Хранилище новостей за последние N дней (по умолчанию 3) в SQLite.

Зачем: классификатор умеет только определить тему одного текста. Чтобы
отвечать на вопросы «что там по спорту за три дня», нужен слой данных
с датами и поиском — он здесь.

Таблица `news`: url (уникальный), rubric, title, text, published, day, fetched_at.
Каждая новость живёт ровно `keep_days` календарных дней, затем удаляется.
"""
from __future__ import annotations

import concurrent.futures as futures
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from .collect_data import clean_text, extract_lead, fetch, parse_rss_items
from .config import DATA_DIR, MIN_TEXT_LEN, RUBRICS

DB_PATH = DATA_DIR / "news.db"

# Для ежедневного сбора берём шесть рубрик датасета плюс политику.
DAILY_RUBRICS: dict[str, str] = {
    **RUBRICS,
    "world": "https://lenta.ru/rss/news/world",
    "russia": "https://lenta.ru/rss/news/russia",
}

# Пользователь спрашивает «политика», а в RSS это две рубрики.
POLITICS = {"world", "russia"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    url        TEXT UNIQUE NOT NULL,
    rubric     TEXT NOT NULL,
    title      TEXT NOT NULL,
    text       TEXT NOT NULL,
    published  TEXT,
    day        TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_news_day ON news(day);
CREATE INDEX IF NOT EXISTS idx_news_rubric ON news(rubric);
"""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def parse_published(raw: str) -> datetime | None:
    """RSS pubDate вида 'Wed, 19 Nov 2026 12:00:00 +0300' -> aware datetime."""
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def prune(conn: sqlite3.Connection, keep_days: int = 3) -> int:
    """Удалить всё старше keep_days календарных дней (сегодня включительно)."""
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
    cur = conn.execute("DELETE FROM news WHERE day < ?", (cutoff,))
    conn.commit()
    return cur.rowcount


def upsert_many(conn: sqlite3.Connection, rows: list[dict[str, str]]) -> int:
    """INSERT OR IGNORE по url. Возвращает число реально новых записей."""
    if not rows:
        return 0
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inserted = 0
    for row in rows:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO news (url, rubric, title, text, published, day, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["url"],
                row["rubric"],
                row["title"],
                row["text"],
                row.get("published", ""),
                row["day"],
                now,
            ),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted


def _enrich(item: dict[str, str], rubric: str, day: str) -> dict[str, str] | None:
    try:
        article = fetch(item["link"], timeout=20, retries=2)
        lead = extract_lead(article)
    except Exception:  # noqa: BLE001 - статья могла удалиться
        lead = ""
    text = clean_text(f"{item['title']}. {lead}" if lead else item["title"])
    if len(text) < MIN_TEXT_LEN:
        return None
    return {
        "url": item["link"],
        "rubric": rubric,
        "title": item["title"],
        "text": text,
        "published": item.get("published", ""),
        "day": day,
    }


def ingest(
    conn: sqlite3.Connection,
    keep_days: int = 3,
    rubrics: dict[str, str] | None = None,
    verbose: bool = True,
) -> dict[str, int]:
    """Скачать RSS, отфильтровать по дате, сохранить новые, почистить старое."""
    rubrics = rubrics or DAILY_RUBRICS
    cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
    counts: dict[str, int] = {}

    for rubric, url in rubrics.items():
        try:
            items = parse_rss_items(fetch(url))
        except Exception as exc:  # noqa: BLE001 - лента могла отвалиться
            if verbose:
                print(f"[{rubric}] пропуск: {exc}", file=sys.stderr)
            counts[rubric] = 0
            continue

        fresh: list[dict[str, str]] = []
        for item in items:
            dt = parse_published(item.get("published", ""))
            if dt is not None and dt < cutoff:
                continue
            day = (dt or datetime.now(timezone.utc)).date().isoformat()
            fresh.append({**item, "day": day})

        with futures.ThreadPoolExecutor(max_workers=8) as pool:
            rows = [
                r
                for r in pool.map(lambda it, rb=rubric: _enrich(it, rb, it["day"]), fresh)
                if r
            ]
        counts[rubric] = upsert_many(conn, rows)
        if verbose:
            print(f"[{rubric}] в ленте {len(items)}, свежих {len(fresh)}, новых {counts[rubric]}", file=sys.stderr)

    removed = prune(conn, keep_days)
    if verbose:
        print(f"Удалено записей старше {keep_days} дней: {removed}", file=sys.stderr)
    return counts


def _rubric_filter(rubric: str | None) -> tuple[str, list[str]]:
    if not rubric or rubric == "all":
        return "", []
    if rubric == "politics":
        names = sorted(POLITICS)
        return f" AND rubric IN ({','.join('?' * len(names))})", names
    return " AND rubric = ?", [rubric]


def query(
    conn: sqlite3.Connection,
    rubric: str | None = None,
    keep_days: int = 3,
    limit: int = 50,
) -> list[dict]:
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
    where, params = _rubric_filter(rubric)
    sql = f"SELECT * FROM news WHERE day >= ?{where} ORDER BY published DESC, id DESC LIMIT ?"
    rows = conn.execute(sql, [cutoff, *params, limit]).fetchall()
    return [dict(r) for r in rows]


def search(
    conn: sqlite3.Connection,
    query_text: str,
    rubric: str | None = None,
    keep_days: int = 3,
    limit: int = 5,
) -> list[dict]:
    """Поиск по свежим новостям через TF-IDF (без интернета и LLM)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    docs = query(conn, rubric=rubric, keep_days=keep_days, limit=300)
    if len(docs) < 2 or not query_text.strip():
        return docs[:limit]

    corpus = [f"{d['title']} {d['text']}" for d in docs]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus + [query_text])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = scores.argsort()[::-1]
    return [docs[i] for i in order[:limit] if scores[i] > 0]


def stats(conn: sqlite3.Connection, keep_days: int = 3) -> dict[str, int]:
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
    rows = conn.execute(
        "SELECT rubric, COUNT(*) AS n FROM news WHERE day >= ? GROUP BY rubric ORDER BY n DESC",
        (cutoff,),
    ).fetchall()
    return {r["rubric"]: r["n"] for r in rows}
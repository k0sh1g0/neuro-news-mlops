"""Хранилище новостей за последние N дней (по умолчанию 3) в SQLite.

Зачем: классификатор умеет только определить тему одного текста. Чтобы
отвечать на вопросы «что там по спорту за три дня», нужен слой данных
с датами и поиском — он здесь.

Таблица `news`: url (уникальный), rubric, title, text, published, day, fetched_at
+ `source` (lenta.ru / rbc.ru / tass.ru / ...), `category` (рубрика сайта-источника,
как её назвал сам источник: «Политика», «Экономика и бизнес», ...).

Каждая новость живёт ровно `keep_days` календарных дней, затем удаляется.

Поверх хранилища построен RAG-слой (см. `rag.py`): поиск по свежим новостям
(эмбеддинги или TF-IDF) с оценкой релевантности, порогом и проверкой, что
в базе вообще есть данные за запрошенный период.
"""
from __future__ import annotations

import concurrent.futures as futures
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from .collect_data import clean_text, extract_lead, fetch, parse_rss_items
from .config import DATA_DIR, MIN_TEXT_LEN, RUBRICS

DB_PATH = DATA_DIR / "news.db"

# --- источники -------------------------------------------------------------

# Lenta.ru: рубрики — как в датасете (плюс политика = world + russia).
LENTA_RUBRICS: dict[str, str] = {
    **RUBRICS,
    "world": "https://lenta.ru/rss/news/world",
    "russia": "https://lenta.ru/rss/news/russia",
}

# Одна общая лента на источник: рубрика берётся из <category> в RSS.
# (У TASS/Коммерсанта/РБК/РГ категории в фиде есть, у Lenta — тоже.)
GENERAL_FEEDS: dict[str, str] = {
    "lenta.ru": "https://lenta.ru/rss/news",
    "rbc.ru": "https://rssexport.rbc.ru/rbcnews/news/30/full.rss",
    "tass.ru": "https://tass.ru/rss/v2.xml",
    "kommersant.ru": "https://www.kommersant.ru/RSS/news.xml",
    "rg.ru": "https://rg.ru/xml/index.xml",
}

# Рубрики сайтов-источников (русские названия из <category>) → наши рубрики.
# Всё, что не попало в словарь, становится "other" (в датасете таких классов нет).
CATEGORY_MAP: dict[str, str] = {
    # спорт
    "спорт": "sport", "sport": "sport",
    # наука и техника
    "наука": "science", "наука и техника": "science", "технологии": "science",
    "технологии и медиа": "science", "космос": "science", "высокие технологии": "science",
    "наука и технологии": "science", "технологии будущего": "science", "интернет": "science",
    # культура
    "культура": "culture", "культура и искусство": "culture", "искусство": "culture",
    "кино": "culture", "музыка": "culture", "театр": "culture", "шоу-бизнес": "culture",
    "культура и развлечения": "culture",
    # экономика
    "экономика": "economics", "экономика и бизнес": "economics", "бизнес": "economics",
    "финансы": "economics", "деньги": "economics", "рынки": "economics", "компании": "economics",
    # медиа
    "медиа": "media", "интернет и сми": "media", "сми": "media", "масс-медиа": "media",
    # путешествия
    "путешествия": "travel", "туризм": "travel", "путешествия и туризм": "travel",
    # политика и общество (в датасете такого класса нет — для RAG «политика» идёт сюда)
    "политика": "politics", "политика и экономика": "politics", "мир": "politics",
    "россия": "politics", "в мире": "politics", "в россии": "politics",
    "общество": "politics", "власть": "politics", "страна": "politics",
    "силовые структуры": "politics", "происшествия": "politics", "события дня": "politics",
    "армия и оружие": "politics", "международные отношения": "politics",
    "конфликты": "politics", "безопасность": "politics", "экс-ссср": "politics",
    "законы": "politics", "госструктуры": "politics", "парламент": "politics",
}

# «Политика» пользователя = эти рубрики в базе (у Lenta это world + russia,
# у остальных источников политика уже сведена в одну рубрику «politics»).
POLITICS = {"world", "russia", "politics"}

# Совместимость: раньше DAILY_RUBRICS = LENTA_RUBRICS.
DAILY_RUBRICS = LENTA_RUBRICS

SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    url        TEXT UNIQUE NOT NULL,
    rubric     TEXT NOT NULL,
    title      TEXT NOT NULL,
    text       TEXT NOT NULL,
    published  TEXT,
    day        TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    source     TEXT NOT NULL DEFAULT 'lenta.ru',
    category   TEXT NOT NULL DEFAULT '',
    retriever  TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_news_day ON news(day);
CREATE INDEX IF NOT EXISTS idx_news_rubric ON news(rubric);
CREATE INDEX IF NOT EXISTS idx_news_source ON news(source);
"""

# Миграция старой базы (без source/category): добавляем колонки, не теряя данные.
_MIGRATIONS = [
    ("source", "ALTER TABLE news ADD COLUMN source TEXT NOT NULL DEFAULT 'lenta.ru'"),
    ("category", "ALTER TABLE news ADD COLUMN category TEXT NOT NULL DEFAULT ''"),
    ("retriever", "ALTER TABLE news ADD COLUMN retriever TEXT NOT NULL DEFAULT ''"),
]


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Создать таблицу/индексы и мигрировать старую базу (без source/category/retriever)."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS news (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            url        TEXT UNIQUE NOT NULL,
            rubric     TEXT NOT NULL,
            title      TEXT NOT NULL,
            text       TEXT NOT NULL,
            published  TEXT,
            day        TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            source     TEXT NOT NULL DEFAULT 'lenta.ru',
            category   TEXT NOT NULL DEFAULT ''
        )
        """
    )
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(news)")}
    for name, ddl in _MIGRATIONS:
        if name not in cols:
            conn.execute(ddl)
    conn.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_news_day ON news(day);
        CREATE INDEX IF NOT EXISTS idx_news_rubric ON news(rubric);
        CREATE INDEX IF NOT EXISTS idx_news_source ON news(source);
        """
    )
    conn.commit()


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _ensure_schema(conn)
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
            INSERT OR IGNORE INTO news
                (url, rubric, title, text, published, day, fetched_at, source, category, retriever)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["url"],
                row["rubric"],
                row["title"],
                row["text"],
                row.get("published", ""),
                row["day"],
                now,
                row.get("source", "lenta.ru"),
                row.get("category", ""),
                row.get("retriever", ""),
            ),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted


def source_from_url(url: str) -> str:
    """«https://www.rbc.ru/...» -> «rbc.ru»; lenta.ru — по умолчанию."""
    m = re.match(r"https?://(?:www\.)?([^/]+)", url or "")
    if not m:
        return "lenta.ru"
    host = m.group(1).lower()
    return host


def map_category(category: str | None) -> str:
    """Рубрика сайта-источника («Политика», «Экономика и бизнес») -> наша рубрика."""
    if not category:
        return "other"
    return CATEGORY_MAP.get(category.strip().lower(), "other")


def classify_other(text: str) -> str:
    """Разметить «other»-новость нашей обученной нейросетью (TopicMLP).

    Если модель недоступна (не обучена / нет torch) — возвращает None,
    и новость остаётся «other».
    """
    try:
        from .tools import get_tools

        raw = get_tools().classify_text(text)
        import json

        data = json.loads(raw)
        label = data.get("label")
        confidence = float(data.get("confidence", 0.0))
        # низкая уверенность — лучше оставить «other», чем разметить неверно
        if label in ("sport", "science", "culture", "economics", "media", "travel") and confidence >= 0.45:
            return label
        return None
    except Exception:  # noqa: BLE001 - модель не обязательна
        return None


def _enrich(item: dict[str, str], rubric: str, day: str) -> dict[str, str] | None:
    try:
        article = fetch(item["link"], timeout=20, retries=2)
        lead = extract_lead(article)
    except Exception:  # noqa: BLE001 - статья могла удалиться
        lead = ""
    # если статью не удалось скачать (часто бывает у ТАСС/РБК/К), берём описание из RSS
    if not lead:
        lead = item.get("description", "")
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
        "source": item.get("source", "lenta.ru"),
        "category": item.get("category", ""),
    }


def _parse_feed_item(item: dict) -> tuple[str, str]:
    """(рубрика, категория) из элемента RSS."""
    category = (item.get("category") or "").strip()
    if category:
        return map_category(category), category
    # у Lenta-лент по рубрикам категории может не быть — берём рубрику из имени фида
    return item.get("rubric_hint") or "other", ""


def _ingest_feed(
    conn: sqlite3.Connection,
    feed_name: str,
    url: str,
    keep_days: int,
    fixed_rubric: str | None,
    verbose: bool,
) -> int:
    """Скачать одну RSS-ленту, разобрать, обогатить и сохранить."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
    try:
        items = parse_rss_items(fetch(url))
    except Exception as exc:  # noqa: BLE001 - лента могла отвалиться
        if verbose:
            print(f"[{feed_name}] пропуск: {exc}", file=sys.stderr)
        return 0

    fresh: list[dict[str, str]] = []
    for item in items:
        dt = parse_published(item.get("published", ""))
        if dt is not None and dt < cutoff:
            continue
        day = (dt or datetime.now(timezone.utc)).date().isoformat()
        item = {**item, "day": day, "source": source_from_url(item["link"])}
        if fixed_rubric:
            item["rubric_hint"] = fixed_rubric
            item["category"] = item.get("category", "")
        else:
            item["category"] = item.get("category", "")
        fresh.append(item)

    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        def enrich(it: dict[str, str]) -> dict[str, str] | None:
            rubric, category = _parse_feed_item(it)
            row = _enrich({**it, "category": category}, rubric, it["day"])
            if row is not None and row["rubric"] == "other":
                # рубрика сайта не из нашего словаря — размечаем нашей нейросетью;
                # если модель не уверена (confidence < 0.45), оставляем «other»
                predicted = classify_other(row["text"])
                if predicted:
                    row["rubric"] = predicted
                    row["retriever"] = "classifier"
            return row

        rows = [r for r in pool.map(enrich, fresh) if r]
    inserted = upsert_many(conn, rows)
    if verbose:
        print(
            f"[{feed_name}] в ленте {len(items)}, свежих {len(fresh)}, новых {inserted}",
            file=sys.stderr,
        )
    return inserted


def ingest(
    conn: sqlite3.Connection,
    keep_days: int = 3,
    rubrics: dict[str, str] | None = None,
    sources: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, int]:
    """Скачать RSS, отфильтровать по дате, сохранить новые, почистить старое.

    `rubrics` — явный словарь {имя ленты: url} (как раньше, Lenta по рубрикам).
    `sources` — список источников из `GENERAL_FEEDS` (lenta.ru, rbc.ru, tass.ru,
    kommersant.ru, rg.ru); по умолчанию все.
    """
    counts: dict[str, int] = {}
    if rubrics is not None:
        # явный режим «как раньше»: лента = рубрика
        for rubric, url in rubrics.items():
            counts[rubric] = _ingest_feed(conn, rubric, url, keep_days, rubric, verbose)
    else:
        chosen = sources or list(GENERAL_FEEDS)
        for source in chosen:
            url = GENERAL_FEEDS.get(source)
            if not url:
                if verbose:
                    print(f"[{source}] неизвестный источник, пропуск", file=sys.stderr)
                counts[source] = 0
                continue
            counts[source] = _ingest_feed(conn, source, url, keep_days, None, verbose)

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
    source: str | None = None,
) -> list[dict]:
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
    where, params = _rubric_filter(rubric)
    if source and source != "all":
        where += " AND source = ?"
        params = [*params, source]
    sql = f"SELECT * FROM news WHERE day >= ?{where} ORDER BY published DESC, id DESC LIMIT ?"
    rows = conn.execute(sql, [cutoff, *params, limit]).fetchall()
    return [dict(r) for r in rows]


def search(
    conn: sqlite3.Connection,
    query_text: str,
    rubric: str | None = None,
    keep_days: int = 3,
    limit: int = 5,
    source: str | None = None,
) -> list[dict]:
    """Поиск по свежим новостям через TF-IDF (без интернета и LLM)."""
    return search_scored(
        conn, query_text, rubric=rubric, keep_days=keep_days, limit=limit,
        min_score=0.0, source=source,
    )


def search_scored(
    conn: sqlite3.Connection,
    query_text: str,
    rubric: str | None = None,
    keep_days: int = 3,
    limit: int = 5,
    min_score: float = 0.05,
    source: str | None = None,
) -> list[dict]:
    """TF-IDF поиск с оценкой релевантности.

    Каждый результат получает поле `score` (косинусное сходство 0..1),
    результаты ниже `min_score` отбрасываются. `min_score=0.0` возвращает
    всё, у чего сходство больше нуля (поведение старого `search`).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    docs = query(conn, rubric=rubric, keep_days=keep_days, limit=300, source=source)
    if len(docs) < 2 or not query_text.strip():
        return [{**d, "score": 0.0} for d in docs[:limit]]

    corpus = [f"{d['title']} {d['text']}" for d in docs]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus + [query_text])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = scores.argsort()[::-1]
    found: list[dict] = []
    for i in order:
        if scores[i] <= 0 or scores[i] < min_score:
            continue
        found.append({**docs[i], "score": round(float(scores[i]), 4)})
        if len(found) >= limit:
            break
    return found


def stats(conn: sqlite3.Connection, keep_days: int = 3) -> dict[str, int]:
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
    rows = conn.execute(
        "SELECT rubric, COUNT(*) AS n FROM news WHERE day >= ? GROUP BY rubric ORDER BY n DESC",
        (cutoff,),
    ).fetchall()
    return {r["rubric"]: r["n"] for r in rows}


def stats_by_source(conn: sqlite3.Connection, keep_days: int = 3) -> dict[str, int]:
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
    rows = conn.execute(
        "SELECT source, COUNT(*) AS n FROM news WHERE day >= ? GROUP BY source ORDER BY n DESC",
        (cutoff,),
    ).fetchall()
    return {r["source"]: r["n"] for r in rows}


# --- даты: периоды и хронология --------------------------------------------

_NUM_WORDS = {
    "один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "две недели": 14, "неделю": 7, "неделя": 7, "месяц": 30,
}
_NUM_RE = re.compile(r"(\d+)\s*(дн|день|дня|дней|сут)", re.IGNORECASE)
_WORD_RE = re.compile(
    r"\b(один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"две\s+недели|неделю|неделя|месяц)\b",
    re.IGNORECASE,
)
_WEEK_RE = re.compile(r"\b(недел|7\s*дн)", re.IGNORECASE)
_TODAY_RE = re.compile(r"\b(сегодня|за сегодня|на сегодня|сейчас)\b", re.IGNORECASE)
_YESTERDAY_RE = re.compile(r"\b(вчера|за вчера)\b", re.IGNORECASE)
_WEEK_WORD_RE = re.compile(r"\b(за\s+неделю|эту\s+неделю|на\s+неделе)\b", re.IGNORECASE)


def parse_period(question: str) -> int | None:
    """Достать из вопроса число дней: «за три дня» -> 3, «за неделю» -> 7, «вчера» -> 1.

    Возвращает None, если про период в вопросе ничего не сказано.
    """
    q = question.lower()
    m = _NUM_RE.search(q)
    if m:
        return max(1, min(int(m.group(1)), 30))
    m = _WORD_RE.search(q)
    if m:
        word = re.sub(r"\s+", " ", m.group(1))
        if word in _NUM_WORDS:
            return _NUM_WORDS[word]
    if _WEEK_WORD_RE.search(q) or _WEEK_RE.search(q):
        return 7
    if _YESTERDAY_RE.search(q):
        return 1
    if _TODAY_RE.search(q):
        return 1
    return None


def date_range(conn: sqlite3.Connection, keep_days: int = 3) -> tuple[str | None, str | None]:
    """Самый ранний и самый поздний день, за который в базе есть новости."""
    row = conn.execute("SELECT MIN(day) AS lo, MAX(day) AS hi FROM news").fetchone()
    if row is None or row["lo"] is None:
        return None, None
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=keep_days - 1)).isoformat()
    row = conn.execute(
        "SELECT MIN(day) AS lo, MAX(day) AS hi FROM news WHERE day >= ?", (cutoff,)
    ).fetchone()
    return row["lo"], row["hi"]


def timeline(
    conn: sqlite3.Connection,
    rubric: str | None = None,
    keep_days: int = 3,
    limit: int = 30,
    source: str | None = None,
) -> list[dict]:
    """Хронология: новости, сгруппированные по дням (сначала самые свежие)."""
    rows = query(conn, rubric=rubric, keep_days=keep_days, limit=limit, source=source)
    by_day: dict[str, list[dict]] = {}
    for row in rows:
        by_day.setdefault(row["day"], []).append(row)

    def _key(item: dict) -> datetime:
        return parse_published(item.get("published", "")) or datetime.min.replace(tzinfo=timezone.utc)

    groups: list[dict] = []
    for day in sorted(by_day, reverse=True):
        items = sorted(by_day[day], key=_key, reverse=True)
        groups.append({"day": day, "count": len(items), "items": items})
    return groups

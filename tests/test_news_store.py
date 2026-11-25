"""Тесты хранилища новостей и ассистента (без сети и без LLM)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.news_assistant import build_digest, detect_rubric, extractive_answer
from src.news_store import connect, prune, query, search, stats, upsert_many


def make_row(url: str, rubric: str, title: str, text: str, days_ago: int = 0) -> dict:
    day = (datetime.now(timezone.utc).date() - timedelta(days=days_ago)).isoformat()
    return {
        "url": url,
        "rubric": rubric,
        "title": title,
        "text": text,
        "published": "",
        "day": day,
    }


@pytest.fixture()
def conn(tmp_path):
    connection = connect(tmp_path / "test_news.db")
    yield connection
    connection.close()


def test_upsert_deduplicates_by_url(conn):
    row = make_row("https://lenta.ru/a", "sport", "Матч", "Матч закончился победой хозяев")
    assert upsert_many(conn, [row]) == 1
    assert upsert_many(conn, [row]) == 0
    assert conn.execute("SELECT COUNT(*) AS n FROM news").fetchone()["n"] == 1


def test_prune_removes_old_rows(conn):
    upsert_many(conn, [
        make_row("https://lenta.ru/new", "sport", "Свежая", "Свежая новость про матч", days_ago=0),
        make_row("https://lenta.ru/old", "sport", "Старая", "Старая новость про матч", days_ago=10),
    ])
    assert conn.execute("SELECT COUNT(*) AS n FROM news").fetchone()["n"] == 2
    assert prune(conn, keep_days=3) == 1
    assert conn.execute("SELECT COUNT(*) AS n FROM news").fetchone()["n"] == 1


def test_query_filters_by_rubric(conn):
    upsert_many(conn, [
        make_row("https://lenta.ru/1", "sport", "Хоккей", "Матч по хоккею"),
        make_row("https://lenta.ru/2", "science", "Космос", "Учёные нашли воду"),
    ])
    assert [r["rubric"] for r in query(conn, rubric="sport")] == ["sport"]
    assert len(query(conn)) == 2


def test_politics_merges_world_and_russia(conn):
    upsert_many(conn, [
        make_row("https://lenta.ru/1", "world", "Саммит", "Прошёл саммит"),
        make_row("https://lenta.ru/2", "russia", "Дума", "Приняли закон"),
        make_row("https://lenta.ru/3", "sport", "Матч", "Сыграли матч"),
    ])
    rubrics = {r["rubric"] for r in query(conn, rubric="politics")}
    assert rubrics == {"world", "russia"}


def test_stats_counts_by_rubric(conn):
    upsert_many(conn, [
        make_row("https://lenta.ru/1", "sport", "A", "текст про спорт"),
        make_row("https://lenta.ru/2", "sport", "B", "ещё спорт"),
        make_row("https://lenta.ru/3", "science", "C", "текст про науку"),
    ])
    assert stats(conn) == {"sport": 2, "science": 1}


def test_search_finds_relevant_news(conn):
    upsert_many(conn, [
        make_row("https://lenta.ru/1", "science", "Телескоп", "Астрономы увидели новую экзопланету в созвездии Лиры"),
        make_row("https://lenta.ru/2", "sport", "Футбол", "Команда забила три гола и выиграла матч"),
        make_row("https://lenta.ru/3", "culture", "Кино", "Режиссёр представил новый фильм на фестивале"),
    ])
    found = search(conn, "экзопланета телескоп", limit=1)
    assert found and found[0]["rubric"] == "science"


@pytest.mark.parametrize(
    "question, expected",
    [
        ("что там по спорту", "sport"),
        ("новости науки за три дня", "science"),
        ("что в политике", "politics"),
        ("курс рубля и ставка", "economics"),
        ("премьера фильма", "culture"),
    ],
)
def test_detect_rubric(question, expected):
    assert detect_rubric(question) == expected


def test_detect_rubric_unknown_returns_none():
    assert detect_rubric("привет, как дела") is None


def test_digest_and_extractive_answer():
    items = [make_row("https://lenta.ru/1", "sport", "Хоккей", "Сборная победила")]
    digest = build_digest(items)
    assert "1. [sport" in digest
    assert "Хоккей" in digest
    answer = extractive_answer("что по спорту", items, "sport", 3)
    assert "Хоккей" in answer
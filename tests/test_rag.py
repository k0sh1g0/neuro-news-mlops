"""Тесты RAG-ядра, функций ассистента и инструментов 4+ (без сети и без LLM)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from src.news_assistant import CAPABILITIES, detect_rubric
from src.llm import MockLLM
from src.agent_json import run_agent_json
from src.agent_native import run_agent_native
from src.tools import TOOL_SCHEMAS
from src.news_store import connect, date_range, parse_period, query, search_scored, timeline, upsert_many
from src.rag import (
    _stem,
    answer_question,
    build_timeline,
    compare_topics,
    digest_by_topic,
    get_stats,
    plan_question,
)
from src.tools import tool_ask_news, tool_compare, tool_digest, tool_news_db_stats, tool_timeline


def make_row(url: str, rubric: str, title: str, text: str, days_ago: int = 0, hour: int = 12) -> dict:
    now = datetime.now(timezone.utc)
    day = (now.date() - timedelta(days=days_ago)).isoformat()
    return {
        "url": url,
        "rubric": rubric,
        "title": title,
        "text": text,
        "published": "",
        "day": day,
        "hour": hour,
    }


@pytest.fixture()
def conn(tmp_path):
    connection = connect(tmp_path / "test_rag.db")
    yield connection
    connection.close()


@pytest.fixture()
def filled(conn, monkeypatch):
    """Есть данные и MockLLM вместо реального LLM: тесты не зависят от news.db и сети."""
    import src.rag as rag_module
    monkeypatch.setattr(rag_module, "get_llm", lambda: MockLLM())
    upsert_many(conn, [
        make_row("https://lenta.ru/1", "sport", "Сборная выиграла матч", "Сборная России победила в хоккейном матче со счётом 3:1."),
        make_row("https://lenta.ru/2", "sport", "Теннисистка вышла в топ-5", "Мирра Андреева вошла в топ-5 теннисистов по призовым.", days_ago=1),
        make_row("https://lenta.ru/3", "science", "Экзопланета найдена", "Астрономы с телескопом увидели новую экзопланету в созвездии Лиры.", days_ago=1),
        make_row("https://lenta.ru/4", "world", "Саммит прошёл", "В Женеве прошёл международный саммит по безопасности."),
        make_row("https://lenta.ru/5", "russia", "Приняли закон", "Дума приняла новый закон о выборах."),
        make_row("https://lenta.ru/6", "culture", "Премьера фильма", "Режиссёр представил новый фильм на фестивале.", days_ago=2),
    ])
    return conn
    upsert_many(conn, [
        make_row("https://lenta.ru/1", "sport", "Сборная выиграла матч", "Сборная России победила в хоккейном матче со счётом 3:1."),
        make_row("https://lenta.ru/2", "sport", "Теннисистка вышла в топ-5", "Мирра Андреева вошла в топ-5 теннисистов по призовым.", days_ago=1),
        make_row("https://lenta.ru/3", "science", "Экзопланета найдена", "Астрономы с телескопом увидели новую экзопланету в созвездии Лиры.", days_ago=1),
        make_row("https://lenta.ru/4", "world", "Саммит прошёл", "В Женеве прошёл международный саммит по безопасности."),
        make_row("https://lenta.ru/5", "russia", "Приняли закон", "Дума приняла новый закон о выборах."),
        make_row("https://lenta.ru/6", "culture", "Премьера фильма", "Режиссёр представил новый фильм на фестивале.", days_ago=2),
    ])
    return conn


# --- парсинг периода ---

@pytest.mark.parametrize(
    "question, expected",
    [
        ("что там по спорту за три дня", 3),
        ("новости за 7 дней", 7),
        ("что нового за неделю", 7),
        ("что вчера было в спорте", 1),
        ("новости за сегодня", 1),
        ("что было за пять дней", 5),
        ("что там по спорту", None),
    ],
)
def test_parse_period(question, expected):
    assert parse_period(question) == expected


def test_plan_question_joins_nothing_without_time():
    plan = plan_question("что там по спорту")
    assert plan.rubric == "sport"
    assert plan.days is None
    assert plan.keep_days == 3


def test_plan_question_keeps_explicit_days():
    plan = plan_question("что там по спорту за 7 дней")
    assert plan.days == 7 and plan.keep_days == 7


def test_stem_matches_inflections():
    assert _stem("экзопланеты") == _stem("экзопланета")
    assert _stem("новостях") == _stem("новости")


# --- ответ вручную собранной базой-моком (без настоящей news.db) ---

def test_answer_question_uses_mock_without_llm(conn, monkeypatch):
    import src.rag as rag_module
    upsert_many(conn, [
        make_row("https://lenta.ru/1", "sport", "Сборная выиграла матч", "Сборная России победила в хоккейном матче со счётом 3:1."),
    ])
    # без conn=: answer_question сам откроет базу через rag.connect — подменяем его на тестовую
    monkeypatch.setattr(rag_module, "get_llm", lambda: MockLLM())

    class NonClosingConn:
        """Прокси, игнорирующий close(): answer_question закрывает своё соединение."""

        def __init__(self, inner):
            self._inner = inner

        def close(self):
            pass

        def __getattr__(self, name):
            return getattr(self._inner, name)

    proxy = NonClosingConn(conn)
    monkeypatch.setattr(rag_module, "connect", lambda: proxy)
    result = answer_question("что там по спорту", verbose=False)
    assert result.status == "ok"
    assert all(it["rubric"] == "sport" for it in result.items)
    assert "Источники: 1" in result.answer
    out = answer_question("посоветуй фильм на вечер", verbose=False)
    assert out.status == "out_of_scope"
    assert "Что умею" in out.answer


# --- RAG: ответ есть ---

def test_answer_question_by_rubric(filled):
    result = answer_question("что там по спорту", conn=filled, verbose=False)
    assert result.status == "ok"
    assert result.rubric == "sport"
    assert len(result.items) == 2
    assert all(it["rubric"] == "sport" for it in result.items)
    assert "сборная" in result.answer.lower()
    assert "Источники: 1" in result.answer


def test_answer_question_politics_merges_world_and_russia(filled):
    result = answer_question("что в политике", conn=filled, verbose=False)
    assert result.status == "ok"
    assert {it["rubric"] for it in result.items} == {"world", "russia"}


def test_answer_question_free_query_finds_relevant(filled):
    result = answer_question("какие новости про экзопланету", conn=filled, verbose=False)
    assert result.status == "ok"
    assert result.rubric is None
    assert result.items and result.items[0]["rubric"] == "science"


def test_answer_question_with_refinement_inside_rubric(filled):
    result = answer_question("что в спорте про теннисистку Андрееву", conn=filled, verbose=False)
    assert result.status == "ok"
    assert result.items
    assert "теннис" in result.items[0]["text"].lower() or "Андреева" in result.items[0]["title"]


# --- RAG: честное «не знаю» ---

def test_answer_question_out_of_scope_gives_capabilities(filled):
    result = answer_question("посоветуй фильм на вечер", conn=filled, verbose=False)
    assert result.status == "out_of_scope"
    assert result.items == []
    assert "Не могу ответить" in result.answer
    assert "Что умею" in result.answer
    assert result.answer.count(") ") >= 4


def test_answer_question_no_data_for_topic(filled, tmp_path):
    # база без культуры
    small = connect(tmp_path / "small.db")
    upsert_many(small, [make_row("https://lenta.ru/1", "sport", "Матч", "Хоккейный матч закончился победой.")])
    result = answer_question("что в культуре", conn=small, verbose=False)
    assert result.status == "no_data"
    assert result.items == []
    assert "Не могу ответить" in result.answer
    assert "sport" in result.answer  # подсказка, что есть в базе
    small.close()


def test_answer_question_nonsense_query_not_hallucinated(filled):
    result = answer_question("расскажи про квантовых бегемотов", conn=filled, verbose=False)
    assert result.status in ("no_data", "low_relevance")
    assert result.items == []
    assert "Не могу ответить" in result.answer


def test_answer_question_empty_db_says_ingest(tmp_path):
    empty = connect(tmp_path / "empty.db")
    result = answer_question("что там по спорту", conn=empty, verbose=False)
    assert result.status == "no_data"
    assert "ingest" in result.answer
    empty.close()


def test_answer_question_period_not_covered(filled):
    result = answer_question("что там по спорту за 14 дней", conn=filled, verbose=False)
    # в тестовой базе есть новости за 3 дня — они и должны найтись
    assert result.status == "ok"
    assert result.days == 14


def test_answer_question_period_not_covered_empty_window(filled, tmp_path):
    # в базе есть только новость 10-дневной давности, а просят 14 дней — честное «нет данных»
    old = connect(tmp_path / "old2.db")
    upsert_many(old, [
        make_row("https://lenta.ru/old", "science", "Старое открытие", "Учёные открыли новую экзопланету.", days_ago=9),
    ])
    result = answer_question("что там по спорту за 14 дней", conn=old, verbose=False)
    assert result.status == "no_data"
    assert "14" in result.answer
    old.close()


def test_answer_question_period_from_question_is_respected(filled, tmp_path):
    # в базе есть новость 10-дневной давности; вопрос «за 10 дней» должен её найти
    old = connect(tmp_path / "old.db")
    upsert_many(old, [
        make_row("https://lenta.ru/old", "science", "Старое открытие", "Учёные открыли новую экзопланету.", days_ago=9),
    ])
    fresh = answer_question("что там по спорту", conn=old, verbose=False)
    assert fresh.status == "no_data"
    asked = answer_question("что там по науке за 10 дней", conn=old, verbose=False)
    assert asked.status == "ok" and asked.days == 10
    old.close()


# --- функции ассистента ---

def test_timeline_groups_by_day(filled):
    result = build_timeline(conn=filled, keep_days=3)
    assert result["status"] == "ok"
    days = [g["day"] for g in result["groups"]]
    assert days == sorted(days, reverse=True)
    assert sum(g["count"] for g in result["groups"]) == 6


def test_timeline_by_rubric(filled):
    result = build_timeline(rubric="sport", conn=filled)
    assert result["status"] == "ok"
    assert all(it["rubric"] == "sport" for g in result["groups"] for it in g["items"])
    assert "Хронология" in result["text"]


def test_digest_by_topic(filled):
    result = digest_by_topic(rubric="science", conn=filled)
    assert result["status"] == "ok"
    assert [it["rubric"] for it in result["items"]] == ["science"]
    assert "Дайджест" in result["text"]


def test_compare_topics(filled):
    result = compare_topics("sport", "science", conn=filled)
    assert result["status"] == "ok"
    assert result["counts"] == {"sport": 2, "science": 1}
    assert "Больше новостей: Спорт" in result["text"]


def test_stats_reports_dates(filled):
    result = get_stats(conn=filled)
    assert result["status"] == "ok"
    assert sum(result["counts"].values()) == 6
    assert result["dates"][0] <= result["dates"][1]


def test_search_scored_has_scores_and_threshold(filled):
    found = search_scored(filled, "экзопланета телескоп", limit=3, min_score=0.05)
    assert found and found[0]["rubric"] == "science"
    assert found[0]["score"] > 0
    nothing = search_scored(filled, "экзопланета телескоп", limit=3, min_score=0.95)
    assert nothing == []


# --- инструменты агента (4+) ---

def test_tool_ask_news_json(filled, tmp_path, monkeypatch):
    # инструменты работают с настоящей data/news.db, проверяем только контракт
    payload = json.loads(tool_ask_news("что там по спорту"))
    assert "status" in payload and "answer" in payload


def test_tool_timeline_and_digest_and_compare():
    timeline_payload = json.loads(tool_timeline("sport"))
    assert "groups" in timeline_payload or timeline_payload["status"] == "no_data"
    digest_payload = json.loads(tool_digest("science"))
    assert "title" in json.dumps(digest_payload)
    compare_payload = json.loads(tool_compare("sport science"))
    assert "counts" in compare_payload
    stats_payload = json.loads(tool_news_db_stats())
    assert "counts" in stats_payload



def test_tool_compare_requires_two():
    payload = json.loads(tool_compare("sport"))
    assert "error" in payload


def test_capabilities_mention_all_functions():
    for word in ("хронологию", "дайджест", "сравнивать", "статистику"):
        assert word in CAPABILITIES.lower()


# --- агенты с новостными RAG-инструментами (офлайн, MockLLM) ---

def test_native_agent_news_question_calls_ask_news():
    result = run_agent_native("что там по спорту за три дня", llm=MockLLM(), verbose=False)
    assert [s["tool"] for s in result["steps"]] == ["ask_news"]
    assert result["answer"]


def test_tool_ask_news_returns_status_and_items():
    payload = json.loads(tool_ask_news("какая завтра погода в Москве"))
    assert payload["status"] == "out_of_scope"
    assert payload["items"] == []
    ok = json.loads(tool_ask_news("что там по спорту"))
    assert ok["status"] in ("ok", "no_data")


def test_native_agent_timeline_question_calls_get_timeline():
    result = run_agent_native("расскажи хронологию спорта", llm=MockLLM(), verbose=False)
    assert [s["tool"] for s in result["steps"]] == ["get_timeline"]
    # база может быть пустой (новости старше 3 дней) — тогда честное «нет новостей»
    assert "Хронология" in result["answer"] or "хронологии нет" in result["answer"]


def test_json_agent_news_question_calls_ask_news():
    result = run_agent_json("что там по спорту за три дня", llm=MockLLM(), verbose=False)
    assert [s["tool"] for s in result["steps"]] == ["ask_news"]
    assert "новостям" in result["answer"]


def test_json_agent_digest_and_compare():
    digest = run_agent_json("сделай дайджест по науке", llm=MockLLM(), verbose=False)
    assert [s["tool"] for s in digest["steps"]] == ["topic_digest"]
    compare = run_agent_json("сравни спорт и науку", llm=MockLLM(), verbose=False)
    assert [s["tool"] for s in compare["steps"]] == ["compare_topics"]


def test_tool_schemas_cover_rag_tools():
    names = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    assert {"ask_news", "get_timeline", "topic_digest", "compare_topics", "news_db_stats"} <= names


def test_detect_rubric_unchanged():
    assert detect_rubric("что там по спорту") == "sport"


def test_rag_with_custom_llm_not_mock(filled, monkeypatch):
    class EchoLLM:
        def __init__(self):
            self.prompts = []

        def ask(self, prompt, temperature=0.2):
            self.prompts.append(prompt)
            return "Ответ модели. Источники: 1"

    llm = EchoLLM()
    import src.rag as rag_module
    # filled уже подменила get_llm на MockLLM; переопределяем на нашу эхо-модель
    monkeypatch.setattr(rag_module, "get_llm", lambda: llm)
    result = answer_question("что там по спорту", conn=filled, verbose=False)
    assert result.answer == "Ответ модели. Источники: 1"
    assert llm.prompts and "Новости:" in llm.prompts[0]
    assert "Что умею" in llm.prompts[0]


# --- эмбеддинги и мульти-источники ---

def test_hashing_embedder_deterministic_and_normalized():
    from src.embeddings import HashingEmbedder

    emb = HashingEmbedder(dim=128)
    a = emb.embed(["сборная выиграла матч по хоккею", "курс рубля вырос"])
    b = emb.embed(["сборная выиграла матч по хоккею", "курс рубля вырос"])
    assert a.shape == (2, 128)
    assert (a == b).all()
    norms = (a ** 2).sum(axis=1)
    assert abs(float(norms[0]) - 1.0) < 1e-4


def test_hashing_embedder_similarity_orders_related_first():
    from src.embeddings import HashingEmbedder

    emb = HashingEmbedder()
    docs = ["Сборная России победила в хоккейном матче со счётом 3:1",
            "Центробанк повысил ключевую ставку из-за инфляции",
            "Учёные открыли новую экзопланету в созвездии Лиры"]
    matrix = emb.embed(docs)
    scores = emb.similarity(emb.embed(["хоккейный матч сборная"])[0], matrix)
    assert scores.shape == (3,)
    assert int(scores.argmax()) == 0


def test_retrieve_semantic_returns_embeddings_for_query(filled):
    from src.embeddings import HashingEmbedder
    from src.rag import QuestionPlan, retrieve_semantic

    plan = QuestionPlan(rubric=None, days=3, keep_days=3, query_text="экзопланета телескоп",
                        keywords=["экзопланета", "телескоп"])
    found = retrieve_semantic(filled, plan, limit=3, embedder=HashingEmbedder())
    assert found and found[0]["rubric"] == "science"
    assert found[0]["retriever"] == "embedding"
    assert found[0]["score"] > 0


def test_retrieve_semantic_empty_for_garbage(filled):
    from src.embeddings import HashingEmbedder
    from src.rag import QuestionPlan, retrieve_semantic

    plan = QuestionPlan(rubric=None, days=3, keep_days=3, query_text="квантовые бегемоты",
                        keywords=["квантовые", "бегемоты"])
    assert retrieve_semantic(filled, plan, limit=3, embedder=HashingEmbedder()) == []


def test_answer_question_with_embeddings(filled):
    from src.embeddings import HashingEmbedder

    result = answer_question("какие новости про экзопланету", conn=filled, verbose=False,
                             embedder=HashingEmbedder())
    assert result.status == "ok"
    assert result.items[0]["rubric"] == "science"


def test_answer_question_tfidf_retriever_still_works(filled):
    result = answer_question("какие новости про экзопланету", conn=filled, verbose=False,
                             retriever="tfidf")
    assert result.status == "ok"
    assert result.items[0]["retriever"] == "tfidf"


def test_embeddings_fallback_when_provider_unavailable(monkeypatch):
    from src.embeddings import OllamaEmbedder, build_vector_index, get_embedder, load_vector_index

    monkeypatch.setattr("src.embeddings.VECTORS_FILE", tmp := __import__("pathlib").Path(__file__).with_name("_emb_test.npz"))
    try:
        conn = connect(":memory:")
        upsert_many(conn, [make_row("https://lenta.ru/1", "sport", "Матч", "Хоккейный матч закончился победой.")])
        dead = OllamaEmbedder(model="no-such-model", base_url="http://127.0.0.1:1", timeout=1)
        n = build_vector_index(conn, keep_days=3, embedder=dead)
        assert n == 1
        data = load_vector_index(keep_days=3)
        assert data is not None and data["provider"] == "hashing"
        assert data["vectors"].shape[0] == 1
        assert get_embedder() is not None
    finally:
        tmp.unlink(missing_ok=True)


def test_map_category_and_source():
    from src.news_store import map_category, source_from_url

    assert map_category("Политика") == "politics"
    assert map_category("Экономика и бизнес") == "economics"
    assert map_category("Спорт") == "sport"
    assert map_category("Неведомая рубрика") == "other"
    assert map_category("") == "other"
    assert source_from_url("https://www.rbc.ru/economics/123") == "rbc.ru"
    assert source_from_url("https://tass.ru/politika/1") == "tass.ru"
    assert source_from_url("https://lenta.ru/news/1/") == "lenta.ru"
    assert source_from_url("") == "lenta.ru"


def test_source_filter_and_stats_by_source(conn):
    from src.news_store import stats_by_source

    upsert_many(conn, [
        {**make_row("https://lenta.ru/1", "sport", "Матч", "Хоккейный матч закончился победой."), "source": "lenta.ru"},
        {**make_row("https://tass.ru/2", "sport", "Матч2", "Сборная выиграла матч по хоккею."), "source": "tass.ru"},
        {**make_row("https://rbc.ru/3", "economics", "Ставка", "Центробанк повысил ключевую ставку."), "source": "rbc.ru"},
    ])
    assert len(query(conn, source="tass.ru")) == 1
    assert len(query(conn, source="lenta.ru")) == 1
    assert len(query(conn)) == 3
    assert stats_by_source(conn) == {"lenta.ru": 1, "tass.ru": 1, "rbc.ru": 1}


def test_digest_contains_source_and_rubric_politics_merges_all(conn):
    from src.news_store import stats

    upsert_many(conn, [
        {**make_row("https://tass.ru/1", "politics", "Саммит", "Прошёл международный саммит."), "source": "tass.ru", "category": "Политика"},
        {**make_row("https://lenta.ru/2", "world", "Переговоры", "Начались переговоры."), "source": "lenta.ru", "category": "Мир"},
    ])
    assert stats(conn) == {"politics": 1, "world": 1}
    assert len(query(conn, rubric="politics")) == 2


def test_rag_does_not_call_llm_when_no_data(filled, tmp_path, monkeypatch):
    class BoomLLM:
        def ask(self, prompt, temperature=0.2):
            raise AssertionError("LLM не должна вызываться без данных")

    import src.rag as rag_module
    monkeypatch.setattr(rag_module, "get_llm", lambda: BoomLLM())
    small = connect(tmp_path / "small.db")
    upsert_many(small, [make_row("https://lenta.ru/1", "sport", "Матч", "Хоккейный матч закончился победой.")])
    result = answer_question("что в культуре", conn=small, verbose=False)
    assert result.status == "no_data"
    small.close()

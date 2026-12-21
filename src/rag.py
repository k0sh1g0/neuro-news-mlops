"""RAG-ядро новостного ассистента: retrieve → check → generate.

Что такое RAG здесь, по шагам:
  1. **Retrieval** — из вопроса достаём тему, период и поисковый запрос,
     затем ищем в SQLite (рубрика + TF-IDF с оценкой сходства).
  2. **Grounding** — если новостей нет или они нерелевантны вопросу
     (сходство ниже порога, а период не покрыт базой), отвечать нечем:
     возвращаем честное «не знаю» с подсказкой, что я умею.
  3. **Generation** — только когда контекст найден: LLM формулирует ответ
     строго по найденным новостям, либо детерминированная выжимка без LLM.

Функции ассистента (CLI: `python -m src.news_assistant <команда>`):
  * `answer_question`  — ответ на вопрос по новостям (`ask`);
  * `build_timeline`   — хронология событий по дням (`timeline`);
  * `digest_by_topic`  — дайджест/сводка по рубрике за период (`digest`);
  * `compare_topics`   — сравнение двух рубрик (`compare`);
  * `get_stats`        — сколько новостей и за какие даты в базе (`stats`).
  * `ingest_news`      — сбор свежих новостей (`ingest`).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .config import RUBRIC_TITLES
import numpy as np
from .embeddings import (
    Embedder,
    HashingEmbedder,
    OllamaEmbedder,
    get_embedder,
    is_ollama_available,
)
from .llm import MockLLM, get_llm
from .news_store import (
    DB_PATH,
    POLITICS,
    connect,
    date_range,
    ingest,
    parse_period,
    query,
    search_scored,
    stats,
    stats_by_source,
    timeline,
)

RUBRIC_WORDS: dict[str, list[str]] = {
    "sport": ["спорт", "матч", "футбол", "хокке", "олимпи", "тренер", "игрок", "сборная", "побед", "теннис"],
    "science": ["наук", "учён", "учен", "исследов", "космос", "медицин", "открыт", "учёные", "ученые", "технолог"],
    "politics": ["политик", "власт", "президент", "правительств", "дум", "кремл", "министр", "выбор", "закон"],
    "economics": ["эконом", "ставк", "банк", "рубл", "доллар", "компан", "бизнес", "цен", "инфляц", "бюджет"],
    "culture": ["культур", "кино", "фильм", "музык", "театр", "выставк", "книг", "концерт"],
    "media": ["медиа", "телевид", "интернет", "соцсет", "издан", "журналист", "блогер"],
    "travel": ["путешеств", "туризм", "отдых", "курорт", "авиа", "билет", "поездк", "отель"],
}

# Ложные друзья, которые не должны включать рубрику:
# «посоветуй фильм на вечер» — это не новости культуры, «погода в Москве» — не политика.
RUBRIC_STOP_PHRASES: dict[str, list[str]] = {
    "culture": ["фильм на вечер", "посоветуй фильм", "посмотреть фильм"],
    "politics": ["погода", "власть денег"],
    "science": ["технологии будущего"],
}

# Слова-заглушки, которые ничего не говорят о теме новости. Из вопроса они
# выкидываются, чтобы TF-IDF сравнивал только «содержательные» слова.
STOPWORDS = {
    "что", "там", "по", "за", "в", "на", "и", "а", "но", "с", "со", "к", "ко", "о", "об",
    "про", "для", "от", "до", "из", "у", "же", "ли", "бы", "не", "ни", "это", "эти",
    "этот", "эта", "тот", "та", "все", "всё", "как", "какие", "какой", "какая", "какое",
    "сколько", "когда", "где", "куда", "почему", "зачем", "кто", "мне", "меня", "мой",
    "мои", "мы", "вы", "они", "он", "она", "оно", "есть", "было", "были", "был", "была",
    "будет", "будут", "последние", "последних", "свежие", "свежих", "новые", "новых",
    "новости", "новостей", "новость", "покажи", "расскажи", "скажи", "дай", "можно",
    "нужно", "надо", "пожалуйста", "сегодня", "вчера", "неделю", "дня", "дней", "день",
    "суток", "сутки", "два", "две", "три", "четыре", "пять", "шесть", "семь", "восемь",
    "девять", "десять", "один", "одну", "месяц", "тут", "здесь", "ещё", "еще", "или",
    "так", "также", "тоже", "только", "уже", "бы", "чем", "при", "над", "под", "между",
    "сегодня", "завтра", "посоветуй", "совет", "посмотреть", "вечер", "сегодняшний",
    "какая", "какой", "какое", "какие", "почему", "зачем", "где", "куда", "как",
    "погода", "сколько", "стоит", "есть", "ли", "фильм", "кино", "нового", "новое",
}

# Что ассистент умеет — показывается пользователю, когда ответить нечем.
CAPABILITIES = (
    "Я новостной ассистент: отвечаю только по новостям, которые есть в локальной базе "
    "(Lenta.ru, РБК, ТАСС, Коммерсантъ, Российская газета; по умолчанию за последние 3 дня). Что умею:\n"
    "  1) отвечать на вопросы по новостям — «что там по спорту за три дня?», "
    "«что нового про экзопланеты?»;\n"
    "  2) строить хронологию событий по дням — timeline (можно указать тему и период);\n"
    "  3) делать дайджест по рубрике за период — digest;\n"
    "  4) сравнивать две рубрики — compare;\n"
    "  5) показывать статистику базы — stats (в том числе по источникам).\n"
    "Если вопрос не про новости или таких новостей в базе нет — переформулируйте вопрос "
    "или укажите тему из списка: sport, science, politics, economics, culture, media, travel."
)


@dataclass
class QuestionPlan:
    """Разбор вопроса на структурированные поля."""
    rubric: str | None
    days: int | None          # сколько дней явно попросил пользователь (None — не указано)
    keep_days: int            # сколько дней реально искать в базе
    query_text: str           # запрос для TF-IDF (очищенный от слов-заглушек)
    keywords: list[str] = field(default_factory=list)


@dataclass
class RagResult:
    """Ответ RAG-ядра: что нашли, чем ответили и что дальше делать."""
    answer: str
    status: str               # "ok" | "no_data" | "low_relevance" | "out_of_scope"
    items: list[dict]
    rubric: str | None
    days: int
    scores: list[float] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "status": self.status,
            "rubric": self.rubric,
            "days": self.days,
            "scores": self.scores,
            "suggestions": self.suggestions,
            "items": self.items,
        }


def _stem(word: str) -> str:
    """Очень лёгкий стеммер: отрезает падежные окончания, чтобы «экзопланеты» ~ «экзопланета»."""
    w = word.lower().replace("ё", "е")
    for suffix in ("иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими",
                   "ая", "яя", "ое", "ее", "ые", "ие", "ый", "ий", "ой", "ом", "ем",
                   "ах", "ях", "ам", "ям", "ов", "ев", "ей", "ую", "юю", "а", "я", "ы", "и", "у", "ю", "е", "о"):
        if len(w) - len(suffix) >= 4 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def _forms(word: str) -> set[str]:
    """Пара стем-форм слова: полная и укороченная на 2 буквы (основа).

    «Нобелевскую» → «нобелевск»/«нобелев», «Нобелевская» → «нобелевск»/«нобелев»;
    «премию» → «преми»/«пре», «премия» → «преми»/«пре». Совпадение хотя бы
    одной формы уже означает «то же слово в другой форме».
    """
    base = _stem(word)
    forms = {base}
    if len(base) >= 7:
        forms.add(base[:-2])
    return forms


def _keywords_in_text(keywords: list[str], item: dict) -> bool:
    """Есть ли в новости хотя бы одно ключевое слово вопроса (с учётом стемминга)."""
    if not keywords:
        return False
    haystack = _tokenize(f"{item.get('title', '')} {item.get('text', '')}")
    stems: set[str] = set()
    for w in haystack:
        stems |= _forms(w)
    return any(_forms(k) & stems for k in keywords)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е"))


def _content_words(question: str) -> list[str]:
    return [w for w in _tokenize(question) if w not in STOPWORDS and len(w) >= 3]


def detect_rubric(question: str) -> str | None:
    q = _normalize(question)
    best, hits = None, 0
    for rubric, words in RUBRIC_WORDS.items():
        for phrase in RUBRIC_STOP_PHRASES.get(rubric, []):
            if phrase in q:
                q = q.replace(phrase, " ")
        n = sum(1 for w in words if w in q)
        if n > hits:
            best, hits = rubric, n
    return best


def _normalize(text: str) -> str:
    """Нижний регистр + «ё» -> «е»: «учёные» и «ученые» должны совпадать."""
    return text.lower().replace("ё", "е")


def _keywords_in_text(keywords: list[str], item: dict) -> bool:
    """Есть ли в новости хотя бы одно ключевое слово вопроса (с учётом стемминга)."""
    if not keywords:
        return False
    haystack = _tokenize(f"{item.get('title', '')} {item.get('text', '')}")
    stems = {_stem(w) for w in haystack}
    return any(_stem(k) in stems for k in keywords)


def plan_question(question: str) -> QuestionPlan:
    """Разобрать вопрос: тема, период, поисковый запрос."""
    rubric = detect_rubric(question)
    asked_days = parse_period(question)
    keep_days = asked_days or 3
    keywords = _content_words(question)
    # Если слово вопроса — само название рубрики, для TF-IDF оно бесполезно
    # (новости этой рубрики и так отфильтрованы), но оставляем его в keywords.
    query_text = " ".join(keywords) or question
    return QuestionPlan(
        rubric=rubric,
        days=asked_days,
        keep_days=keep_days,
        query_text=query_text,
        keywords=keywords,
    )


def _days_phrase(days: int) -> str:
    if days % 10 == 1 and days % 100 != 11:
        word = "день"
    elif 2 <= days % 10 <= 4 and not 12 <= days % 100 <= 14:
        word = "дня"
    else:
        word = "дней"
    return f"{days} {word}"


def _available_dates_text(conn, keep_days: int) -> str:
    """Старый хелпер; оставлен для совместимости — даты считает date_range."""
    lo, hi = date_range(conn, keep_days=keep_days)
    if not lo:
        return ""
    if lo == hi:
        return f"доступные даты в базе: {lo}"
    return f"доступные даты в базе: {lo} — {hi}"


def _no_data_answer(conn, plan: QuestionPlan, reason: str, status: str = "no_data") -> RagResult:
    lo, hi = date_range(conn, keep_days=plan.keep_days)
    all_lo, all_hi = date_range(conn, keep_days=10_000)
    parts = [f"Не могу ответить: {reason}."]
    if all_lo and not lo:
        # данные в базе есть, но не за запрошенный период — говорим, за какие даты они есть
        parts.append(
            f"За последние {_days_phrase(plan.keep_days)} новостей в базе нет; "
            f"есть новости за {all_lo} — {all_hi}."
        )
    elif all_lo:
        parts.append(f"В базе есть новости за {all_lo} — {all_hi}.")
    else:
        parts.append("База новостей пуста — сначала соберите новости: python -m src.news_assistant ingest.")
    parts.append("")
    parts.append(CAPABILITIES)
    suggestions = _suggestions(conn, plan)
    return RagResult(
        answer="\n".join(parts),
        status=status,
        items=[],
        rubric=plan.rubric,
        days=plan.keep_days,
        suggestions=suggestions,
    )


def _suggestions(conn, plan: QuestionPlan) -> list[str]:
    """Короткие подсказки: что можно спросить по тому, что есть в базе."""
    out: list[str] = []
    table = stats(conn, keep_days=plan.keep_days) or stats(conn, keep_days=10_000)
    for rubric in list(table)[:4]:
        title = RUBRIC_TITLES.get(rubric, rubric)
        out.append(f"«что там по теме {rubric}» ({title})")
    return out


def source_line(item: dict) -> str:
    """Строка источника для ответа: «lenta.ru» / «rbc.ru, tass.ru»."""
    return item.get("source") or "lenta.ru"


# Порог сходства для эмбеддингов (косинус 0..1). У эмбеддингов шкала ниже, чем
# у TF-IDF, поэтому порог свой; документ релевантен, если сходство ≥ порога
# ИЛИ в нём есть хотя бы одно ключевое слово вопроса (стемминг). Это спасает
# отказы на редких словах вроде «экзопланета»/«НБА», где хэш-эмбеддинги шумят,
# но не пропускает случайные совпадения.
EMBED_MIN_SCORE = 0.3
# У ollaма-эмбеддингов (nomic-embed-text) косинус «просто релевантного» текста
# обычно 0.45-0.65, у хэш-эмбеддингов — ниже; порог зависит от провайдера.
EMBED_MIN_SCORE_OLLAMA = 0.45


def _min_score_for(embedder) -> float:
    return EMBED_MIN_SCORE_OLLAMA if isinstance(embedder, OllamaEmbedder) else EMBED_MIN_SCORE


def _embeddings_ready(embedder) -> bool:
    """Доступен ли провайдер эмбеддингов (Ollama может быть не запущена)."""
    if isinstance(embedder, HashingEmbedder):
        return True
    try:
        return is_ollama_available(embedder)
    except Exception:  # noqa: BLE001
        return False


def _active_embedder(embedder=None):
    """Выбрать эмбеддер: явно переданный / под сохранённый индекс / по настройкам."""
    from .embeddings import get_index_embedder

    return embedder if embedder is not None else get_index_embedder(get_embedder())


def active_retriever_name(embedder=None) -> str:
    """Имя эмбеддера, если векторный поиск реально доступен, иначе 'tfidf'."""
    embedder = _active_embedder(embedder)
    return embedder.name if _embeddings_ready(embedder) else "tfidf"


def retrieve_semantic(
    conn,
    plan: QuestionPlan,
    limit: int = 6,
    embedder=None,
    extra: list[str] | None = None,
) -> list[dict]:
    """Векторный поиск: эмбеддинг вопроса × эмбеддинги свежих новостей (косинус).

    `extra` — слова-уточнения внутри рубрики (для «что в спорте про НБА»
    query = «нба», а не весь вопрос).
    Возвращает [] если эмбеддер недоступен или ничего не прошло порог —
    тогда вызывающий откатывается на TF-IDF.
    """
    embedder = _active_embedder(embedder)
    if not _embeddings_ready(embedder):
        return []
    keywords = extra if extra is not None else plan.keywords
    query_text = " ".join(keywords) if keywords else plan.query_text
    if not query_text.strip():
        return []

    docs = query(conn, rubric=plan.rubric, keep_days=plan.keep_days, limit=300)
    if not docs:
        return []
    try:
        matrix = embedder.embed([f"{d['title']} {d['text']}" for d in docs])
        qvec = embedder.embed([query_text])[0]
        scores = embedder.similarity(qvec, matrix)
    except Exception:  # noqa: BLE001 - сеть/модель отвалились → откат на TF-IDF
        return []

    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if scores.shape[0] != len(docs):
        return []
    order = scores.argsort()[::-1]
    min_score = _min_score_for(embedder)
    found: list[dict] = []
    for i in order:
        score = float(scores[i])
        item = {**docs[i], "score": round(score, 4), "retriever": "embedding"}
        if score >= min_score or _keywords_in_text(keywords, item):
            # слово вопроса реально есть в тексте — это сильный сигнал,
            # даже если эмбеддинг дал низкое сходство (например, редкое слово)
            if _keywords_in_text(keywords, item):
                item["score"] = round(max(score, 0.5), 4)
            found.append(item)
        if len(found) >= limit:
            break
    return found


def retrieve_tfidf(
    conn,
    plan: QuestionPlan,
    limit: int = 6,
    extra: list[str] | None = None,
    min_score: float = 0.05,
) -> list[dict]:
    """Запасной TF-IDF-retriever (как был до эмбеддингов)."""
    keywords = extra if extra is not None else plan.keywords
    query_text = " ".join(keywords) if keywords else plan.query_text
    scored = search_scored(
        conn, query_text, rubric=plan.rubric, keep_days=plan.keep_days,
        limit=limit, min_score=min_score,
    )
    out: list[dict] = []
    for d in scored:
        if _keywords_in_text(keywords, d) or d.get("score", 0) >= 0.25:
            out.append({**d, "retriever": "tfidf"})
    return out[:limit]


def retrieve(conn, plan: QuestionPlan, limit: int = 6, embedder=None, retriever: str = "auto") -> list[dict]:
    """Retrieval: вернуть новости, релевантные вопросу.

    Порядок:
      * есть рубрика и нет уточняющих слов («что там по спорту за три дня») —
        последние новости рубрики;
      * есть рубрика и уточнение («что в спорте про НБА») — эмбеддинги внутри
        рубрики, затем TF-IDF, затем вхождение ключевых слов;
      * нет рубрики — эмбеддинги по всем свежим новостям, затем TF-IDF,
        затем вхождение ключевых слов.

    `retriever`: "auto" (эмбеддинги, если доступны) | "tfidf" (только TF-IDF).
    У каждого результата есть поле `retriever`: embedding/tfidf/rubric/keyword.
    """
    rubric = plan.rubric
    if rubric:
        # «что там по спорту за три дня» — содержательных слов нет, кроме самой рубрики
        extra = _extra_keywords(plan)
        docs = query(conn, rubric=rubric, keep_days=plan.keep_days, limit=300)
        if not extra:
            return [{**d, "retriever": "rubric"} for d in docs[:limit]]

        if retriever != "tfidf":
            found = retrieve_semantic(conn, plan, limit=limit, embedder=embedder, extra=extra)
            if found:
                return found
        scored = search_scored(conn, " ".join(extra), rubric=rubric, keep_days=plan.keep_days,
                               limit=limit, min_score=0.05)
        if scored:
            relevant = [d for d in scored if _keywords_in_text(extra, d)]
            if relevant:
                return [{**d, "retriever": "tfidf"} for d in relevant[:limit]]
        # запасной вариант — вхождение ключевых слов
        hits = [d for d in docs if _keywords_in_text(extra, d)]
        return [{**d, "retriever": "keyword"} for d in hits[:limit]]

    if retriever != "tfidf":
        found = retrieve_semantic(conn, plan, limit=limit, embedder=embedder)
        if found:
            return found
    scored = search_scored(conn, plan.query_text, rubric=None, keep_days=plan.keep_days,
                           limit=limit, min_score=0.05)
    if scored:
        # Отбрасываем случайные совпадения по одному общему слову:
        # документ релевантен, если в нём есть хотя бы одно ключевое слово вопроса.
        relevant = [d for d in scored if _keywords_in_text(plan.keywords, d)]
        if relevant:
            return [{**d, "retriever": "tfidf"} for d in relevant[:limit]]
    # Запасной вариант: поиск по ключевым словам в тексте
    docs = query(conn, rubric=None, keep_days=plan.keep_days, limit=300)
    hits = [d for d in docs if _keywords_in_text(plan.keywords, d)]
    return [{**d, "retriever": "keyword"} for d in hits[:limit]]


def _is_relevant(items: list[dict], plan: QuestionPlan, embedder=None) -> bool:
    """Проверка релевантности найденного: не «пустая» ли это выдача.

    Когда пользователь задал только рубрику («что там по спорту»), последние
    новости рубрики — это и есть ответ. Если в вопросе есть уточнение
    («что в спорте про НБА»), нужен хотя бы один документ, где это уточнение
    реально встречается или семантически близок (score ≥ порога).
    """
    if not items:
        return False
    emb_threshold = _min_score_for(_active_embedder(embedder))
    if plan.rubric:
        extra = _extra_keywords(plan)
        if not extra:
            return True
        for it in items:
            if _keywords_in_text(extra, it):
                return True
            retriever = it.get("retriever", "tfidf")
            threshold = emb_threshold if retriever == "embedding" else 0.05
            if it.get("score", 0) >= threshold:
                return True
        return False
    # Без рубрики: совпадение ключевого слова или уверенное семантическое сходство
    for item in items:
        if _keywords_in_text(plan.keywords, item):
            return True
        retriever = item.get("retriever", "tfidf")
        threshold = emb_threshold if retriever == "embedding" else 0.25
        if item.get("score", 0) >= threshold:
            return True
    return False


# Слова-вопросы и бытовые запросы, которые не являются «новостной темой».
# Если после фильтрации стоп-слов ничего не осталось, а рубрика не определилась —
# это вопрос не про новости («какая завтра погода», «посоветуй фильм»).
# Расширять этот список можно, но осторожно: он влияет на статус out_of_scope.
_NON_NEWS_HINTS = ("погод", "посоветуй", "совет", "как дела", "привет", "анекдот",
                   "рецепт", "курс валют", "пробки")


def _extra_keywords(plan: QuestionPlan) -> list[str]:
    """Содержательные слова вопроса, не являющиеся словами-маркерами рубрики.

    Учитываем и стеммы: «спорту» ~ «спорт», «науке» ~ «наука».
    """
    rubric_words = RUBRIC_WORDS.get(plan.rubric or "", [])
    # сам вопрос-шаблон («что там», «что нового», «за три дня») без слов-маркеров:
    # уточнение — всё, что осталось от вопроса после выкидывания маркеров рубрики
    out = []
    for w in plan.keywords:
        fw = _forms(w)
        if any(fw & _forms(rw) for rw in rubric_words):
            continue
        out.append(w)
    # если уточнений не осталось, но в вопросе было что-то кроме слов рубрики —
    # это общий вопрос «что там по спорту», уточнения нет
    return out


def build_digest(items: list[dict], max_chars: int = 240) -> str:
    lines: list[str] = []
    for i, item in enumerate(items, start=1):
        lead = item["text"][:max_chars]
        src = item.get("source") or "lenta.ru"
        lines.append(f"{i}. [{item['rubric']}, {item['day']}, {src}] {item['title']}\n   {lead}")
    return "\n".join(lines)


def make_prompt(question: str, digest: str, days: int, capabilities: str = CAPABILITIES) -> str:
    return (
        f"Ты новостной ассистент. Ниже заголовки и лиды новостей из разных СМИ за последние {days} дня.\n\n"
        f"Новости:\n{digest}\n\n"
        f"Вопрос: {question}\n\n"
        "Ответь 2–4 предложениями связного текста на русском, без нумерованных списков. "
        "Опирайся ТОЛЬКО на эти новости. Если в новостях нет ответа — скажи об этом прямо "
        "и не придумывай, а также напомни, что ты умеешь:\n"
        f"{capabilities}\n"
        "В конце отдельной строкой перечисли номера использованных новостей "
        "в формате 'Источники: 1, 3'."
    )


def extractive_answer(question: str, items: list[dict], rubric: str | None, days: int) -> str:  # noqa: ARG001
    topic = f"тема: {rubric}" if rubric else "по твоему запросу"
    head = f"За последние {days} дня нашлось {len(items)} новостей ({topic})."
    bullets = "\n".join(f"  {i}. {it['title']} ({it['day']})" for i, it in enumerate(items, start=1))
    return f"{head}\n{bullets}\n\nЭто выжимка заголовков. Чтобы получить связный ответ, нужен доступ к LLM\n(см. docs/GUIDE.md, раздел «Агент»), но факты уже взяты из реальных новостей."


def _mock_answer(question: str, items: list[dict], rubric: str | None, days: int) -> str:
    """Детерминированный «ответ» без LLM: заголовки + источники."""
    topic = RUBRIC_TITLES.get(rubric or "", rubric or "по запросу")
    lines = [f"За последние {days} дня по теме «{topic}» нашлось {len(items)} новостей:"]
    for i, it in enumerate(items[:3], start=1):
        src = f", {it['source']}" if it.get("source") else ""
        lines.append(f"  {i}. {it['title']} ({it['day']}{src})")
    lines.append("")
    lines.append("Источники: " + ", ".join(str(i) for i in range(1, min(len(items), 3) + 1)))
    return "\n".join(lines)


def answer_question(
    question: str,
    keep_days: int | None = None,
    limit: int = 6,
    rubric: str | None = "auto",
    use_llm: bool = True,
    verbose: bool = True,
    conn=None,
    retriever: str = "auto",
    embedder=None,
) -> RagResult:
    """Главная функция RAG: вопрос → поиск → проверка → ответ.

    `keep_days=None` — период берётся из вопроса («за три дня»), иначе 3 дня.
    `rubric="auto"` — рубрика определяется по словарю, можно задать явно.
    """
    own_conn = conn is None
    conn = conn or connect()
    try:
        plan = plan_question(question)
        if rubric not in (None, "", "auto"):
            plan.rubric = rubric
        if keep_days is not None:
            plan.keep_days = keep_days
        if verbose and plan.rubric:
            print(f"Определена рубрика: {plan.rubric}", file=sys.stderr)

        # бытовые вопросы вроде «какая завтра погода» — сразу out_of_scope
        if not plan.rubric and any(h in _normalize(question) for h in _NON_NEWS_HINTS):
            return _no_data_answer(
                conn, plan, "это не новостной вопрос", status="out_of_scope"
            )

        if not plan.rubric and not plan.keywords:
            return _no_data_answer(
                conn, plan, "вопрос не про новости или в нём нет темы", status="out_of_scope"
            )

        items = retrieve(conn, plan, limit=limit, embedder=embedder, retriever=retriever)
        if not items:
            if plan.rubric and _extra_keywords(plan):
                reason = (
                    f"в новостях рубрики «{plan.rubric}» за {_days_phrase(plan.keep_days)} "
                    f"не нашлось упоминаний про «{' '.join(_extra_keywords(plan))}»"
                )
            elif plan.rubric:
                reason = f"в базе нет новостей по теме «{plan.rubric}» за {_days_phrase(plan.keep_days)}"
            else:
                reason = f"в базе нет новостей, подходящих под запрос, за {_days_phrase(plan.keep_days)}"
            return _no_data_answer(conn, plan, reason)

        if not _is_relevant(items, plan, embedder=embedder):
            return _no_data_answer(
                conn, plan,
                "найденные новости не относятся к вопросу (низкая релевантность)",
                status="low_relevance",
            )

        digest = build_digest(items)
        llm = get_llm()
        if use_llm and not isinstance(llm, MockLLM):
            try:
                answer = llm.ask(make_prompt(question, digest, plan.keep_days)).strip()
            except Exception as exc:  # noqa: BLE001 - сервер LLM мог быть не запущен
                if verbose:
                    print(
                        f"[rag] LLM недоступна ({type(exc).__name__}: {str(exc)[:120]}), "
                        "показываю выжимку из найденных новостей",
                        file=sys.stderr,
                    )
                answer = _mock_answer(question, items, plan.rubric, plan.keep_days)
        else:
            answer = _mock_answer(question, items, plan.rubric, plan.keep_days)

        return RagResult(
            answer=answer,
            status="ok",
            items=items,
            rubric=plan.rubric,
            days=plan.keep_days,
            scores=[float(it.get("score", 0)) for it in items],
        )
    finally:
        if own_conn:
            conn.close()


# --- функции ассистента -----------------------------------------------------

def build_timeline(
    rubric: str | None = None,
    keep_days: int = 3,
    limit: int = 30,
    conn=None,
) -> dict:
    """Функция 2: хронология новостей по дням (аналог хронологии исторических документов)."""
    own = conn is None
    conn = conn or connect()
    try:
        groups = timeline(conn, rubric=rubric, keep_days=keep_days, limit=limit)
        if not groups:
            return {
                "status": "no_data",
                "rubric": rubric,
                "days": keep_days,
                "groups": [],
                "text": _no_data_answer(conn, QuestionPlan(rubric, keep_days, keep_days, ""), "новостей за этот период в базе нет").answer,
            }
        lines: list[str] = []
        title = RUBRIC_TITLES.get(rubric or "", rubric or "все рубрики")
        lines.append(f"Хронология новостей: {title} (последние {keep_days} дня)")
        for group in groups:
            lines.append(f"\n{group['day']} — {group['count']} новостей:")
            for item in group["items"]:
                lines.append(f"  • [{item['rubric']}, {source_line(item)}] {item['title']}")
        return {
            "status": "ok",
            "rubric": rubric,
            "days": keep_days,
            "groups": groups,
            "text": "\n".join(lines),
        }
    finally:
        if own:
            conn.close()


def digest_by_topic(
    rubric: str | None = None,
    keep_days: int = 3,
    limit: int = 10,
    conn=None,
) -> dict:
    """Функция 3: дайджест — топ новостей рубрики (или всех) за период."""
    own = conn is None
    conn = conn or connect()
    try:
        items = query(conn, rubric=rubric, keep_days=keep_days, limit=limit)
        if not items:
            return {
                "status": "no_data",
                "rubric": rubric,
                "days": keep_days,
                "items": [],
                "text": _no_data_answer(conn, QuestionPlan(rubric, keep_days, keep_days, ""), "новостей за этот период в базе нет").answer,
            }
        title = RUBRIC_TITLES.get(rubric or "", rubric or "все рубрики")
        lines = [f"Дайджест: {title}, последние {keep_days} дня ({len(items)} новостей)"]
        for i, item in enumerate(items, start=1):
            lines.append(f"{i}. [{item['day']}, {source_line(item)}] {item['title']}")
        return {"status": "ok", "rubric": rubric, "days": keep_days, "items": items, "text": "\n".join(lines)}
    finally:
        if own:
            conn.close()


def compare_topics(
    rubric_a: str,
    rubric_b: str,
    keep_days: int = 3,
    conn=None,
) -> dict:
    """Функция 4: сравнение двух рубрик по числу новостей и свежим заголовкам."""
    own = conn is None
    conn = conn or connect()
    try:
        table = stats(conn, keep_days=keep_days)
        count_a = table.get(rubric_a, 0)
        count_b = table.get(rubric_b, 0)
        items_a = query(conn, rubric=rubric_a, keep_days=keep_days, limit=5)
        items_b = query(conn, rubric=rubric_b, keep_days=keep_days, limit=5)
        title_a = RUBRIC_TITLES.get(rubric_a, rubric_a)
        title_b = RUBRIC_TITLES.get(rubric_b, rubric_b)
        lines = [
            f"Сравнение за {keep_days} дня:",
            f"  {title_a} ({rubric_a}): {count_a} новостей",
            f"  {title_b} ({rubric_b}): {count_b} новостей",
        ]
        if count_a > count_b:
            lines.append(f"  Больше новостей: {title_a} (+{count_a - count_b}).")
        elif count_b > count_a:
            lines.append(f"  Больше новостей: {title_b} (+{count_b - count_a}).")
        else:
            lines.append("  Количество новостей одинаковое.")
        for label, items in ((title_a, items_a), (title_b, items_b)):
            if items:
                lines.append(f"\nСвежее в «{label}»:")
                for item in items:
                    lines.append(f"  • [{item['day']}, {source_line(item)}] {item['title']}")
        status = "ok" if (count_a or count_b) else "no_data"
        return {
            "status": status,
            "rubric_a": rubric_a,
            "rubric_b": rubric_b,
            "days": keep_days,
            "counts": {rubric_a: count_a, rubric_b: count_b},
            "items_a": items_a,
            "items_b": items_b,
            "text": "\n".join(lines),
        }
    finally:
        if own:
            conn.close()


def get_stats(keep_days: int = 3, conn=None) -> dict:
    """Функция 5: статистика базы (сколько новостей по рубрикам и за какие даты)."""
    own = conn is None
    conn = conn or connect()
    try:
        table = stats(conn, keep_days=keep_days)
        lo, hi = date_range(conn, keep_days=keep_days)
        if not table:
            return {"status": "no_data", "days": keep_days, "counts": {}, "dates": None, "text": "В базе нет новостей за этот период. Запустите: python -m src.news_assistant ingest"}
        lines = [f"Новости за последние {keep_days} дня ({lo} — {hi}):"]
        for rubric, n in table.items():
            lines.append(f"  {rubric:10s} {n}")
        lines.append(f"Всего: {sum(table.values())}")
        by_source = stats_by_source(conn, keep_days=keep_days)
        if by_source:
            lines.append("")
            lines.append("По источникам:")
            for source, n in by_source.items():
                lines.append(f"  {source:16s} {n}")
        return {"status": "ok", "days": keep_days, "counts": table, "sources": by_source,
                "dates": [lo, hi], "text": "\n".join(lines)}
    finally:
        if own:
            conn.close()


def ingest_news(keep_days: int = 3, conn=None, verbose: bool = True,
                sources: list[str] | None = None) -> dict:
    """Сбор свежих новостей из RSS (Lenta.ru, РБК, ТАСС, Коммерсантъ, РГ)."""
    own = conn is None
    conn = conn or connect()
    try:
        counts = ingest(conn, keep_days=keep_days, verbose=verbose, sources=sources)
        table = stats(conn, keep_days=keep_days)
        by_source = stats_by_source(conn, keep_days=keep_days)
        return {"status": "ok", "counts": counts, "stats": table, "sources": by_source, "db": str(DB_PATH)}
    finally:
        if own:
            conn.close()


def build_embedding_index(keep_days: int = 3, conn=None, embedder=None, verbose: bool = True) -> dict:
    """Пересчитать эмбеддинги новостей в базе (models/embeddings.npz)."""
    from .embeddings import build_vector_index, get_embedder, _saved_provider

    own = conn is None
    conn = conn or connect()
    try:
        embedder = embedder or get_embedder()
        wanted = embedder.name
        n = build_vector_index(conn, keep_days=keep_days, embedder=embedder)
        saved = _saved_provider()
        if verbose:
            note = "" if saved == wanted else f" (запрошен {wanted}, сохранён фолбэк {saved})"
            print(f"[embed] проиндексировано новостей: {n} (провайдер: {saved}){note}", file=sys.stderr)
        return {"status": "ok", "indexed": n, "provider": saved or wanted}
    finally:
        if own:
            conn.close()


def retriever_info(embedder=None) -> dict:
    """Какой retriever реально будет использоваться прямо сейчас."""
    from .embeddings import HashingEmbedder, _saved_provider, get_embedder

    embedder = embedder or get_embedder()
    if isinstance(embedder, HashingEmbedder):
        return {"provider": embedder.name, "dim": embedder.dim, "available": True,
                "note": "офлайн-фолбэк: feature hashing, без нейросети"}
    available = _embeddings_ready(embedder)
    saved = _saved_provider()
    note = "Ollama эмбеддинги" if available else "Ollama недоступна → TF-IDF"
    return {"provider": embedder.name, "available": available, "saved_index": saved, "note": note}


# --- CLI --------------------------------------------------------------------

def ask(question: str, keep_days: int | None = None, limit: int = 6, rubric: str | None = "auto",
        use_llm: bool = True, verbose: bool = True) -> dict:
    """Совместимая обёртка над `answer_question`: возвращает dict."""
    return answer_question(question, keep_days=keep_days, limit=limit, rubric=rubric,
                           use_llm=use_llm, verbose=verbose).to_dict()


def cmd_ingest(args: argparse.Namespace) -> None:
    sources = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None
    result = ingest_news(keep_days=args.days, sources=sources)
    print("\nВ базе по рубрикам:")
    for rubric, n in result["stats"].items():
        print(f"  {rubric:10s} {n}")
    print(f"Всего записей в базе: {sum(result['stats'].values())} -> {result['db']}")
    if result.get("sources"):
        print("По источникам:")
        for source, n in result["sources"].items():
            print(f"  {source:16s} {n}")


def cmd_stats(args: argparse.Namespace) -> None:
    print(get_stats(keep_days=args.days)["text"])


def cmd_embed(args: argparse.Namespace) -> None:
    info = retriever_info()
    print(f"Retriever: {info['provider']} (доступен: {info['available']}) — {info['note']}")
    result = build_embedding_index(keep_days=args.days)
    print(f"Проиндексировано новостей: {result['indexed']}")


def cmd_ask(args: argparse.Namespace) -> None:
    result = answer_question(
        args.question,
        keep_days=args.days,
        limit=args.limit,
        rubric=args.rubric,
        use_llm=not args.no_llm,
        retriever=getattr(args, "retriever", "auto"),
    )
    if args.show_sources and result.items:
        print(build_digest(result.items))
        print()
    print(result.answer)
    if result.items:
        print("\nСсылки:")
        for item in result.items:
            print(f"  [{item['rubric']}, {item['day']}, {source_line(item)}] {item['title']}")
            print(f"    {item['url']}")


def cmd_timeline(args: argparse.Namespace) -> None:
    print(build_timeline(rubric=args.rubric, keep_days=args.days, limit=args.limit)["text"])


def cmd_digest(args: argparse.Namespace) -> None:
    print(digest_by_topic(rubric=args.rubric, keep_days=args.days, limit=args.limit)["text"])


def cmd_compare(args: argparse.Namespace) -> None:
    print(compare_topics(args.rubric_a, args.rubric_b, keep_days=args.days)["text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="скачать свежие новости в базу (все источники)")
    p_ing.add_argument("--days", type=int, default=3, help="сколько дней хранить")
    p_ing.add_argument("--sources", default=None,
                       help="список источников через запятую: lenta.ru,rbc.ru,tass.ru,kommersant.ru,rg.ru")
    p_ing.set_defaults(func=cmd_ingest)

    p_stat = sub.add_parser("stats", help="что уже в базе (рубрики и источники)")
    p_stat.add_argument("--days", type=int, default=3)
    p_stat.set_defaults(func=cmd_stats)

    p_embed = sub.add_parser("embed", help="пересчитать эмбеддинги новостей (vector index)")
    p_embed.add_argument("--days", type=int, default=3)
    p_embed.set_defaults(func=cmd_embed)

    p_ask = sub.add_parser("ask", help="задать вопрос по свежим новостям")
    p_ask.add_argument("question", nargs="+")
    p_ask.add_argument("--days", type=int, default=None, help="сколько дней искать (по умолчанию — из вопроса или 3)")
    p_ask.add_argument("--limit", type=int, default=6, help="сколько новостей дать в контекст")
    p_ask.add_argument("--rubric", default="auto", help="sport/science/politics/... или auto")
    p_ask.add_argument("--retriever", default="auto", choices=["auto", "tfidf"],
                       help="auto — эмбеддинги (если доступны), tfidf — только TF-IDF")
    p_ask.add_argument("--no-llm", action="store_true", help="только выжимка заголовков")
    p_ask.add_argument("--show-sources", action="store_true", help="показать найденные новости")
    p_ask.set_defaults(func=cmd_ask)

    p_tl = sub.add_parser("timeline", help="хронология событий по дням")
    p_tl.add_argument("--rubric", default=None, help="sport/science/politics/... (по умолчанию все)")
    p_tl.add_argument("--days", type=int, default=3)
    p_tl.add_argument("--limit", type=int, default=30)
    p_tl.set_defaults(func=cmd_timeline)

    p_dg = sub.add_parser("digest", help="дайджест по рубрике за период")
    p_dg.add_argument("--rubric", default=None)
    p_dg.add_argument("--days", type=int, default=3)
    p_dg.add_argument("--limit", type=int, default=10)
    p_dg.set_defaults(func=cmd_digest)

    p_cmp = sub.add_parser("compare", help="сравнить две рубрики")
    p_cmp.add_argument("rubric_a")
    p_cmp.add_argument("rubric_b")
    p_cmp.add_argument("--days", type=int, default=3)
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    if hasattr(args, "question") and args.command == "ask":
        args.question = " ".join(args.question)
    args.func(args)


if __name__ == "__main__":
    main()

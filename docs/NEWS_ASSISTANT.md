# Новостной ассистент: RAG + пять функций

Слой, который превращает классификатор в систему, отвечающую на вопросы
по свежим новостям. Реализован в `src/news_store.py` (данные), `src/rag.py`
(RAG-ядро и функции) и `src/news_assistant.py` (CLI).

---

## Что умеет

```powershell
# 1. Собрать свежие новости за последние 3 дня (5 источников: Lenta, РБК, ТАСС, Коммерсантъ, РГ)
python -m src.news_assistant ingest
python -m src.news_assistant ingest --sources lenta.ru,rbc.ru   # только выбранные

# 2. Посмотреть, что в базе (рубрики + источники + даты)
python -m src.news_assistant stats

# 3. Спросить (RAG: вопрос → поиск → ответ или честное «не знаю»)
python -m src.news_assistant ask "что там по спорту за три дня"
python -m src.news_assistant ask "что нового в науке"
python -m src.news_assistant ask "что в политике"
python -m src.news_assistant ask "какие новости про Трампа"
python -m src.news_assistant ask "что в спорте про НБА"

# 4. Хронология событий по дням
python -m src.news_assistant timeline --rubric sport --days 3

# 5. Дайджест по рубрике
python -m src.news_assistant digest --rubric science --days 3 --limit 10

# 6. Сравнение двух рубрик
python -m src.news_assistant compare sport science

# 7. Эмбеддинги: пересчитать векторный индекс и посмотреть провайдера
python -m src.news_assistant embed
python -m src.news_assistant ask "что там по спорту" --no-llm --retriever tfidf   # сравнить с TF-IDF
```

Функции ассистента (все в `src/rag.py`):

| Функция | CLI | Что делает |
|---|---|---|
| `answer_question(question)` | `ask "..."` | RAG-ответ на вопрос по новостям |
| `build_timeline(...)` | `timeline` | хронология событий по дням |
| `digest_by_topic(...)` | `digest` | дайджест/сводка по рубрике |
| `compare_topics(a, b)` | `compare a b` | сравнение двух рубрик |
| `get_stats(...)` | `stats` | сколько новостей, по рубрикам и источникам |
| `ingest_news(...)` | `ingest` | сбор RSS → SQLite (5 источников) |
| `build_embedding_index(...)` | `embed` | пересчёт эмбеддингов (models/embeddings.npz) |

Те же функции доступны агенту как инструменты (`src/tools.py`):
`ask_news`, `get_timeline`, `topic_digest`, `compare_topics`, `news_db_stats`
(плюс старые `classify_text`, `search_news`, `news_stats`).

## Как это устроено (RAG)

```
RSS Lenta.ru, РБК, ТАСС, Коммерсантъ, Российская газета
        │  ingest: фильтр по дате, лид статьи (или description из RSS),
        │  дедупликация по URL, source = домен ссылки
        ▼
SQLite data/news.db   ← новости за последние N дней (по умолчанию 3)
        │  рубрика: category из RSS → CATEGORY_MAP («Политика»→politics,
        │  «Экономика и бизнес»→economics, ...); незнакомая категория →
        │  наша нейросеть TopicMLP (порог 0.45), иначе «other»
        │
        │  plan_question(question): рубрика + период + ключевые слова
        ▼
retrieve(plan): рубрика / эмбеддинги / TF-IDF / вхождение ключевых слов
        │
        ├── ничего не найдено или сходство низкое
        │        → честное «Не могу ответить: ...» + список того, что ассистент умеет
        │
        └── контекст найден
                 → LLM (qwen2.5:7b локально) или детерминированная выжимка
                 → ответ строго по найденным новостям + источники (lenta.ru, rbc.ru, ...)
```

## Источники: 5 СМИ вместо одного

`src/news_store.py`:

- `GENERAL_FEEDS` — одна общая лента на источник: `lenta.ru`, `rbc.ru`,
  `tass.ru`, `kommersant.ru`, `rg.ru`;
- `CATEGORY_MAP` — русские рубрики сайтов (`Политика`, `Экономика и бизнес`,
  `Спорт`, `Технологии и медиа`, ...) → наши рубрики (`politics`, `economics`,
  `sport`, `science`, ...); незнакомая категория → наша обученная нейросеть
  (`classify_other`, confidence ≥ 0.45), иначе `other`;
- у каждой новости есть `source` (домен) и `category` (название рубрики у
  источника); `stats` показывает и рубрики, и источники; `query(..., source=...)`
  фильтрует по источнику;
- «политика» = `world` + `russia` (Lenta) + `politics` (остальные).

## Эмбеддинги: векторный поиск

`src/embeddings.py`:

| Провайдер | Когда включается | Модель | Размерность |
|---|---|---|---|
| `ollama:<model>` | `EMBED_PROVIDER=ollama` или `LLM_BASE_URL` локальный | `nomic-embed-text` | 768 |
| `hashing` | офлайн-фолбэк / `EMBED_PROVIDER=hashing` | feature hashing слов и биграмм | 512 |
| `tfidf` | если эмбеддер недоступен | `news_store.search_scored` | — |

Порядок `retrieve`: эмбеддинги (косинус ≥ порога или совпадение ключевого
слова) → TF-IDF → вхождение слов. Пороги: 0.3 (hashing), 0.45 (Ollama),
0.05 (TF-IDF). Индекс кэшируется в `models/embeddings.npz`; если Ollama не
запущена — откат на hashing, если и его нет — на TF-IDF. Сравнить:
`ask --retriever tfidf`.

Оценка на свежих новостях (`python scripts/eval_retrieval.py`, 11 запросов,
top-6): эмбеддинги — **10/11** попаданий при среднем сходстве 0.227, TF-IDF —
**7/11** при 0.094.

## Что происходит, когда ответа нет

Ассистент не выдумывает. Три статуса:

| Статус | Когда | Что отвечает |
|---|---|---|
| `ok` | нашлись подходящие новости | ответ по контексту + источники |
| `no_data` | новостей за период / по теме нет | «Не могу ответить: ...» + какие даты есть + что умею |
| `low_relevance` | новости есть, но вопрос не про них | то же самое |
| `out_of_scope` | вопрос не про новости («погода», «посоветуй фильм») | «это не новостной вопрос» + список возможностей |

В конце любого ответа без данных печатается `CAPABILITIES` — что ассистент
умеет (отвечать, хронология, дайджест, сравнение, статистика) и примеры
вопросов. Так работает обещанное «не знаю — вот что я умею».

## «Политика» — это две рубрики RSS

В Lenta.ru нет рубрики «политика»: там `world` и `russia`.
Ассистент понимает слово «политика» и ищет по обеим сразу (константа `POLITICS`).

Доступные рубрики: `sport`, `science`, `economics`, `culture`, `media`,
`travel`, `politics` (world+russia).

## Почему это RAG, а не «обученная модель фактов»

Спросить «в каком году умер Пётр I» у нашей сети нельзя — и не нужно.
Факты не хранят в весах классификатора, их хранят в базе и подставляют
в контекст языковой модели. Это называется **RAG** (Retrieval-Augmented
Generation):

- **плюс**: данные можно обновить за секунды, не переобучая модель;
- **плюс**: ответ всегда можно проверить по ссылке-источнику;
- **минус**: нужен поиск и контекстное окно.

Подход «скормить хронологию истории и спросить год смерти Петра I» — это либо
RAG поверх текста, либо fine-tuning LLM на фактах. Fine-tuning хуже для фактов:
модель путает даты и не даёт источников. RAG честнее.

Наша версия — RAG с горизонтом N дней (по умолчанию 3, период можно указать
в вопросе: «за 7 дней», «за неделю», «вчера») и 5 источниками (Lenta.ru, РБК,
ТАСС, Коммерсантъ, Российская газета). Для истории он тоже применим:
достаточно загрузить хронологию в ту же SQLite-таблицу и искать по ней.

## Ежедневный запуск

Windows Task Scheduler, каждый день в 9:00:

```powershell
$action  = New-ScheduledTaskAction -Execute "C:\Users\Майтер\Documents\Neuro\.venv312\Scripts\python.exe" `
  -Argument "-m src.news_assistant ingest" `
  -WorkingDirectory "C:\Users\Майтер\Documents\Neuro"
$trigger = New-ScheduledTaskTrigger -Daily -At 09:00
Register-ScheduledTask -TaskName "NeuroNewsDaily" -Action $action -Trigger $trigger -Description "Сбор новостей за 3 дня"
```

Проверить/удалить:

```powershell
Get-ScheduledTask -TaskName "NeuroNewsDaily"
Unregister-ScheduledTask -TaskName "NeuroNewsDaily" -Confirm:$false
```

Альтернатива без планировщика — просто запускать `ingest` руками раз в день.

## Ограничения (честно)

| Ограничение | Следствие |
|---|---|
| 5 источников (Lenta, РБК, ТАСС, Коммерсантъ, РГ) | повестка уже шире, но не весь рынок |
| N дней | исторические вопросы не покрыты |
| 8 рубрик + other | узкие темы ищутся только по тексту |
| 512-мерный hashing-фолбэк | не понимает синонимы так, как настоящие эмбеддинги |
| локальная 7B | иногда путает нумерацию источников |

Что улучшать дальше: Ollama-эмбеддинги (`ollama pull nomic-embed-text`,
`EMBED_PROVIDER=ollama`), векторная БД (FAISS/Chroma), дедупликация сюжетов
между СМИ, больше источников.

## Тесты

`tests/test_rag.py` — 48 тестов без сети и без LLM (подменяется MockLLM):
парсинг периода, определение рубрики, RAG-ответы `ok` / `no_data` /
`low_relevance` / `out_of_scope`, хронология, дайджест, сравнение, статистика,
инструменты агента, поведение native- и JSON-агентов на новостных вопросах,
эмбеддинги (детерминизм, нормировка, порядок сходства, фолбэк при недоступной
Ollama), мульти-источники (`source_from_url`, `map_category`, фильтр по
источнику, статистика по источникам). Всего в проекте **81 тест**.

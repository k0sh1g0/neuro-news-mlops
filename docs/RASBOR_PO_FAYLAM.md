# Разбор по файлам, функциям и результатам

Документ для защиты: что делает каждый файл, какая функция за что отвечает,
какие есть реализации агента и какие цифры получены.

---

## 1. Корень репозитория

| Файл | Что это |
|------|---------|
| `README.md` | обзор проекта, результаты, быстрый старт, описание всех частей |
| `requirements.txt` | зависимости: torch, mlflow, scikit-learn, pandas, numpy, matplotlib, fastapi, uvicorn, langgraph, openai, dvc, pytest, python-dotenv |
| `.env.example` | шаблон настроек LLM (OpenRouter / Cloudflare / Ollama), без ключей |
| `.gitignore` | что не коммитится: `.venv/`, `models/`, `mlflow.db`, `data/*.csv`, `data/*.db`, `.env` |
| `.dvcignore` | что DVC не отслеживает |
| `.dvc/config`, `.dvc/.gitignore` | конфигурация DVC |
| `data/news.csv.dvc` | DVC-указатель на датасет (md5 `ed27811…`, размер 1 127 350) |
| `mlruns/` | локальные артефакты MLflow (не в git; в архиве `mlflow.db` — всё, что нужно для UI) |

---

## 2. `src/` — по каждому файлу

### `src/config.py`
Константы проекта: `ROOT`, `DATA_DIR`, `MODELS_DIR`, `REPORTS_DIR`, `DATASET_PATH`,
`RAW_DATASET_PATH`, `MLFLOW_DB`, `TRACKING_URI`, `EXPERIMENT_NAME = "news-topic-classifier"`,
`REGISTERED_MODEL_NAME`, `RUBRICS` (6 рубрик Lenta.ru), `RUBRIC_TITLES`,
`MAX_ITEMS_PER_RUBRIC = 200`, `MIN_TEXT_LEN = 40`, `RANDOM_SEED = 42`.

### `src/collect_data.py` — сбор датасета
| Функция | Что делает |
|---------|-----------|
| `fetch(url, timeout, retries)` | скачивает URL с User-Agent, ретраи, исключение при неудаче |
| `clean_text(raw)` | убирает HTML-теги, CDATA, HTML-сущности, лишние пробелы |
| `parse_rss_items(xml)` | разбирает `<item>` без внешних библиотек: title, link, pubDate, category, description |
| `extract_lead(article_html)` | достаёт первые 2 абзаца статьи (`p.topic-body__content-text`), до 600 символов |
| `collect_rubric(label, url)` | качает ленту рубрики, параллельно (8 потоков) обогащает статьи, фильтрует по `MIN_TEXT_LEN` |
| `collect_all(rubrics)` | собирает все рубрики, дедуплицирует по ссылке и заголовку, добавляет `id` |
| `main()` | пишет `data/raw/news_raw.csv` и `data/news.csv` |

### `src/data.py` — загрузка и разбиение
| Функция | Что делает |
|---------|-----------|
| `load_dataset(path)` | читает CSV, проверяет колонки `text`, `label` |
| `split_dataset(df, ...)` | стратифицированное разбиение 70/15/15 (837 / 179 / 180), `random_state=42` |

### `src/model.py` — нейросеть
| Класс/метод | Что делает |
|---|---|
| `TopicMLP(nn.Module)` | `Linear → ReLU → Dropout → Linear`; `forward` возвращает **логиты** (без softmax) |
| `NewsTopicModel(_PythonModel)` | обёртка для MLflow pyfunc: хранит векторизатор, `state_dict`, метки |
| `NewsTopicModel._build()` | лениво собирает `TopicMLP` и грузит веса |
| `NewsTopicModel.predict_proba(texts)` | TF-IDF → тензор → softmax → вероятности |
| `NewsTopicModel.predict(context, model_input, params)` | DataFrame с `text` → `label`, `confidence` |

### `src/train.py` — обучение и MLflow
| Функция | Что делает |
|---------|-----------|
| `CONFIGS` | 5 конфигураций гиперпараметров (lr, hidden, dropout, epochs, batch_size, weight_decay) |
| `set_seed(seed)` | фиксирует random/numpy/torch |
| `to_dense(matrix)` | sparse → float32 ndarray |
| `evaluate(model, X, y)` | loss, accuracy, F1-macro, ROC-AUC OvR, предсказания и вероятности |
| `train_one(cfg, ...)` | цикл обучения с early stopping по `val_f1_macro` (patience=8), хранит лучший `state_dict` |
| `plot_roc(...)` | рисует ROC-кривую по классам, возвращает ROC-AUC |
| `plot_confusion(...)` | строит матрицу ошибок |
| `set_stage(client, version, stage)` | переводит версию в Staging (+ алиас `staging`) |
| `main()` | 5 запусков: логирует параметры, метрики по эпохам, артефакты, теги, регистрирует лучшую модель |

### `src/baselines.py` — сравнение с классикой
`scores(clf, X)` — вероятности/оценки для ROC; `load_neural_network()` — грузит
нашу MLP из `models/`; `_macro_curve(...)` — усреднённая ROC-кривая;
`main()` — обучает LinearSVC, ComplementNB, LogisticRegression, RandomForest,
DecisionTree на тех же TF-IDF и разбиениях, пишет `reports/baselines_comparison.csv`
и `reports/baselines_roc.png`.

### `src/predict.py` — консольный инференс
`show(text, result)` — печатает тему и уверенность; `main()` — читает текст из
аргумента и вызывает `TopicMLP` из `models/`.

### `src/api.py` — REST API
| Функция | Что делает |
|---|---|
| `get_model()` | лениво грузит модель из MLflow Registry: `models:/news-topic-classifier@staging` (или `MODEL_URI`) |
| `lifespan` | прогревает модель на старте |
| `GET /health` | статус + какой `model_uri` загружен |
| `GET /labels` | список классов из модели |
| `POST /predict` | один текст или список → `label`, `confidence`, `top3` |
| `main()` | uvicorn, `--host`, `--port` |

### `src/llm.py` — клиент LLM
| Класс/функция | Что делает |
|---|---|
| `strip_reasoning(text)` | вырезает `…` у моделей рассуждений |
| `ToolCall`, `LLMResponse` | структуры tool call и ответа; `to_assistant_message()` — для истории |
| `ChatAPILLM` | OpenAI-совместимый клиент: `chat(messages, tools)` (tool calling), `ask(prompt)`, `_pick_free_model()` (автовыбор бесплатной модели), `_headers()` |
| `MockLLM` | детерминированная заглушка: `chat()` имитирует tool_calls (classify/search/ask_news/get_timeline/topic_digest/compare_topics), `ask()` — JSON-протокол; `_compose_answer()` собирает ответ из результатов инструментов |
| `get_llm()` | возвращает `ChatAPILLM` если есть ключ/локальный URL, иначе `MockLLM` |
| `_parse_arguments`, `_needs_search`, `_needs_stats`, `_query`, `_extract_question`, `_extract_tail_question`, `_news_text`, `_last_label`, `_rubric_from_text`, `_two_rubrics`, `_rag_short_answer` | вспомогательные разборщики промпта/вопроса для MockLLM |

### `src/tools.py` — инструменты агента
| Класс/функция | Что делает | За ней стоит |
|---|---|---|
| `NewsTools.__init__()` | грузит `config.json`, `labels.json`, `vectorizer.joblib`, `model.pt`; строит TF-IDF-ретривер по `news.csv` | — |
| `NewsTools.classify_text(text)` | тема + confidence + top3 | **наша нейросеть `TopicMLP`** |
| `NewsTools.search_news(query, k)` | похожие новости корпуса | **TF-IDF + косинус** |
| `NewsTools.news_stats(topic)` | количество новостей по темам / доля | **pandas** |
| `tool_classify`, `tool_search`, `tool_stats` | обёртки-инструменты | |
| `tool_ask_news(question)` | RAG-ответ по свежим новостям | `rag.answer_question` |
| `tool_timeline(rubric, keep_days, limit)` | хронология по дням | `rag.build_timeline` |
| `tool_digest(rubric, keep_days, limit)` | дайджест по рубрике | `rag.digest_by_topic` |
| `tool_compare(rubrics)` | сравнить две рубрики | `rag.compare_topics` |
| `tool_news_db_stats(keep_days)` | что есть в базе | `rag.get_stats` |
| `TOOLS` | словарь 8 инструментов | |
| `TOOL_SCHEMAS` | JSON Schema / OpenAI tools для всех 8 | |
| `run_tool(name, args, verbose)` | безопасный вызов: любая ошибка → строка, не исключение | |
| `run_tool_json(name, input_value)` | вызов в JSON-протоколе (аргумент — одна строка `input`) | |

### `src/agent_native.py` — реализация №1
`SYSTEM_PROMPT` (роль и список инструментов); `run_agent_native(user_query,
max_iterations=6, llm, verbose)` — ручной цикл: `llm.chat(messages, tools=TOOL_SCHEMAS)`
→ если `tool_calls`, выполняет каждый через `run_tool`, кладёт результат в
`{"role": "tool", "tool_call_id", "name", "content"}` → повторяет; возвращает
`{"answer", "steps", "implementation": "native"}`.

### `src/agent_json.py` — реализация №2
`SYSTEM_PROMPT` (инструкция возвращать ровно один JSON); `NEEDS_TOOLS` — слова,
при которых нельзя отвечать `final` без вызова инструмента;
`extract_json(text)` — вытаскивает JSON из markdown/текста вокруг;
`run_agent_json(...)` — цикл: `llm.ask(prompt)` → `extract_json` → действие
`classify_text|search_news|news_stats|ask_news|get_timeline|topic_digest|compare_topics|news_db_stats`
или `final`; отслеживает повторы, чинит битый JSON, лимит шагов.

### `src/agent_langgraph.py` — реализация №3
`AgentState` (TypedDict: `messages`, `steps`, `iterations` с `Annotated[..., _append]`);
`build_graph(llm, max_iterations, verbose)` — `StateGraph`: `agent` (вызов LLM) →
`tools` (выполнение `tool_calls`) → `agent`; `route` — условие перехода;
`MemorySaver` — чекпоинтер; `run_agent_langgraph(...)` — `invoke` с
`recursion_limit = 2*max_iterations + 2`.

### `src/run_agents.py` — сравнение реализаций
`main()` — прогоняет вопрос через native / json / langgraph, замеряет время и
число вызовов инструментов, печатает сводку и JSON.

### `src/news_store.py` — хранилище свежих новостей
| Функция | Что делает |
|---|---|
| `_ensure_schema`, `connect(path)` | создаёт/мигрирует таблицу `news` (url, rubric, title, text, published, day, fetched_at, source, category, retriever) |
| `parse_published(raw)` | RSS `pubDate` → aware datetime |
| `today()`, `prune(conn, keep_days)` | сегодняшняя дата; удаляет старое за пределами окна |
| `upsert_many(conn, rows)` | `INSERT OR IGNORE` по url, возвращает число новых |
| `source_from_url(url)` | `https://www.rbc.ru/...` → `rbc.ru` |
| `map_category(category)` | «Политика» → `politics`, «Экономика и бизнес» → `economics`, … |
| `classify_other(text)` | незнакомая рубрика сайта → наша нейросеть (порог 0.45), иначе `other` |
| `_enrich(item, rubric, day)` | тянет статью, берёт лид (или `description` из RSS), собирает текст |
| `_parse_feed_item`, `_ingest_feed` | разбор одной ленты, параллельное обогащение |
| `ingest(conn, keep_days, rubrics, sources)` | сбор всех 5 источников (или явных рубрик), чистка |
| `_rubric_filter(rubric)` | фильтр SQL: `politics` = `world + russia + politics` |
| `query(conn, rubric, keep_days, limit, source)` | выборка свежих новостей |
| `search(conn, query_text, ...)` | TF-IDF-поиск (обёртка над `search_scored` с порогом 0) |
| `search_scored(conn, query_text, ..., min_score)` | TF-IDF + косинус, поле `score`, порог |
| `stats(conn, keep_days)` | количество по рубрикам |
| `stats_by_source(conn, keep_days)` | количество по источникам |
| `parse_period(question)` | «за три дня» → 3, «за неделю» → 7, «вчера» → 1 |
| `date_range(conn, keep_days)` | min/max дата в окне |
| `timeline(conn, rubric, keep_days, limit, source)` | группировка по дням (свежие сверху) |

### `src/embeddings.py` — эмбеддинги
| Класс/функция | Что делает |
|---|---|
| `Embedder` | базовый: `normalize`, `similarity` (косинус) |
| `HashingEmbedder(dim=512)` | офлайн-хэш-эмбеддинги слов, биграмм, префиксов; `embed_one`, `embed` |
| `OllamaEmbedder(model="nomic-embed-text")` | эмбеддинги через Ollama: `POST /api/embed`, fallback `/api/embeddings` |
| `get_embedder()` | выбор по `EMBED_PROVIDER` / локальному `LLM_BASE_URL`: ollama или hashing |
| `is_ollama_available(embedder)` | проверка доступности Ollama |
| `embed_texts`, `embed_query`, `cosine_scores` | утилиты |
| `build_vector_index(conn, keep_days, embedder)` | считает эмбеддинги всех новостей → `models/embeddings.npz`; при недоступности провайдера — фолбэк на hashing |
| `load_vector_index(keep_days)` | читает кэш, фильтрует по окну дней |
| `get_index_embedder` | эмбеддер, соответствующий сохранённому индексу |
| `_provider_choice`, `_fallback_embedder`, `_saved_provider`, `_ollama_base_url` | служебные |

### `src/rag.py` — RAG-ядро и 5 функций
| Функция/класс | Что делает |
|---|---|
| `QuestionPlan`, `RagResult` | разбор вопроса (rubric, days, keep_days, query_text, keywords) и результат (answer, status, items, scores…) |
| `plan_question(question)` | рубрика + период + ключевые слова |
| `detect_rubric(question)` | рубрика по словарю `RUBRIC_WORDS` (с стоп-фразами) |
| `_stem`, `_forms`, `_tokenize`, `_content_words`, `_keywords_in_text`, `_extra_keywords` | лёгкий стеммер, формы слов, фильтр стоп-слов, поиск ключевых слов в новости |
| `retrieve(conn, plan, ...)` | выбор ретривера: рубрика → эмбеддинги → TF-IDF → ключевые слова |
| `retrieve_semantic(...)` | векторный поиск (косинус ≥ порога или слово в тексте) |
| `retrieve_tfidf(...)` | запасной TF-IDF-поиск |
| `_is_relevant(items, plan)` | проверка релевантности выдачи |
| `build_digest(items)` | нумерованный контекст с источником и днём |
| `make_prompt(question, digest, days)` | промпт для LLM + `CAPABILITIES` |
| `extractive_answer`, `_mock_answer` | детерминированные ответы без LLM |
| `answer_question(question, ..., retriever, embedder)` | **функция 1**: RAG-ответ, статусы ok / no_data / low_relevance / out_of_scope |
| `build_timeline(rubric, keep_days, limit)` | **функция 2**: хронология по дням |
| `digest_by_topic(rubric, keep_days, limit)` | **функция 3**: дайджест |
| `compare_topics(a, b, keep_days)` | **функция 4**: сравнение рубрик |
| `get_stats(keep_days)` | **функция 5**: статистика (рубрики + источники + даты) |
| `ingest_news(keep_days, sources)` | сбор новостей (CLI `ingest`) |
| `build_embedding_index(keep_days)` | пересчёт эмбеддингов (CLI `embed`) |
| `retriever_info()` | какой retriever доступен сейчас |
| `_no_data_answer`, `_suggestions`, `_days_phrase` | отказ «не могу ответить» + подсказки |
| `main()` + `cmd_*` | CLI: ingest, stats, embed, ask, timeline, digest, compare |

### `src/news_assistant.py`
Точка входа CLI — реэкспорт из `src/rag.py` (обратная совместимость импортов
`from src.news_assistant import ask, detect_rubric, …`).

### `src/check_llm.py`, `src/log_dataset.py`, `src/fill_dataset.py`, `src/pretty_ui.py`
- `check_llm.py` — `main()`: проверка `chat`/`ask` выбранной LLM.
- `log_dataset.py` — `main()`: дописать `dataset/news.csv` в существующие запуски MLflow.
- `fill_dataset.py` — `main()`: дозаполнить `news.csv` до нужного объёма.
- `pretty_ui.py` — `main()`: цветной вывод таблиц-демо.

---

## 3. `scripts/`

| Файл | Что делает |
|------|-----------|
| `demo_offline.py` | `main()` — прогон 5 вопросов через 3 реализации агента на `MockLLM` (без сети/Ollama) |
| `eval_retrieval.py` | `evaluate(k=6)` и `main()` — 11 запросов, hit@6 и средний score для TF-IDF и эмбеддингов |
| `make_report.py` | `build()` — генерация `docs/REPORT.docx` (схемы, таблицы, скриншоты) |
| `make_otchet.py` | генерация `docs/OTCHET_PROEKTA.md` (живые прогоны: тесты, CLI, eval) |
| `make_otchet_docx.py` | md → `docs/OTCHET_PROEKTA.docx` |
| `make_otchet_part2.py` | добавляет в docx «Приложение В: полный состав файлов и функций» |
| `make_otchet_part3.py` | добавляет приложение В в `OTCHET_PROEKTA.md` |
| `make_screens.py` | рендер скриншотов CLI (`docs/img/cli_*.png`) |
| `make_razbor.py`, `make_razbor_docx.py`, `make_razbor_pdf.py` | рабочий разбор (служебное, в репозиторий не входит) |
| `github_push.py` | заливка через GitHub REST API (служебное) |
| `start_all.ps1`, `stop_all.ps1` | запуск/остановка MLflow UI и API |

---

## 4. `tests/` — 81 тест, все офлайн (MockLLM, без сети)

| Файл | Кол-во | Что проверяет |
|------|--------|---------------|
| `test_agents.py` | 15 | `extract_json` (3 формата + мусор), `run_tool` (неизвестный инструмент, плохие аргументы, `run_tool_json`), лимит итераций, неизвестный инструмент → ошибка в LLM, составной запрос (2 инструмента), битый JSON, LangGraph |
| `test_news_store.py` | 9 | дедупликация по URL, `prune`, фильтр по рубрике, `politics = world+russia`, `stats`, поиск, `detect_rubric` (5 кейсов), digest |
| `test_rag.py` | 45 | `parse_period` (7 кейсов), `plan_question`, стеммер, RAG-статусы ok / no_data / low_relevance / out_of_scope, рубрика + уточнение, политика, пустая база, таймлайн, дайджест, сравнение, статистика, `search_scored`, инструменты, агенты на новостных вопросах, эмбеддинги (детерминизм, нормировка, порядок сходства, фолбэк при недоступной Ollama), мульти-источники (`source_from_url`, `map_category`, фильтр по источнику, статистика по источникам) |

Запуск: `python -m pytest tests -q` → **81 passed**.

---

## 5. Три реализации агента — сравнение

| Реализация | Файл | Что делает модель | Что делает код | Особенность |
|-----------|------|-------------------|----------------|-------------|
| Native tool calling | `agent_native.py` | возвращает `tool_calls` | ручной цикл, результат в `role=tool` | нужна модель с tool calling |
| JSON-протокол | `agent_json.py` | возвращает `{"action","input"}` | `extract_json`, парсинг, повторы, лимит | работает с любой LLM |
| LangGraph | `agent_langgraph.py` | то же | граф `agent → tools → agent`, `MemorySaver` | состояние и переходы — графом |

Все три вызывают одни и те же 8 инструментов из `TOOLS`/`TOOL_SCHEMAS`.
Демо на `MockLLM` (`scripts/demo_offline.py`): на «что там по спорту за три дня»
все три вызывают `ask_news`; на хронологию — `get_timeline`; на «определи тему и
найди похожие» — `classify_text` + `search_news`.

---

## 6. Результаты (фактические цифры из проекта)

### Нейросеть, 5 запусков MLflow
| # | hidden | lr | dropout | batch | best epoch | val F1 | test acc | test F1 | ROC-AUC |
|---|--------|-----|---------|-------|-----------|--------|----------|---------|---------|
| 01 | 256 | 0.0003 | 0.3 | 32 | 18 | **0.9273** | 0.9111 | 0.9110 | 0.9926 |
| 02 | 64 | 0.001 | 0.1 | 16 | 9 | 0.9171 | 0.9111 | 0.9113 | 0.9919 |
| 03 | 256 | 0.001 | 0.3 | 32 | 6 | 0.9112 | 0.9056 | 0.9061 | 0.9928 |
| 04 | 128 | 0.003 | 0.2 | 64 | 9 | 0.9002 | **0.9278** | **0.9277** | 0.9928 |
| 05 | 512 | 0.001 | 0.5 | 32 | 5 | 0.8766 | 0.9000 | 0.9001 | 0.9910 |

Модель для реестра — лучший `val_f1_macro` (запуск 01), `news-topic-classifier`
версия 1, стадия **Staging** + алиас `staging`. Файл: `reports/runs_summary.csv`.

### Сравнение с классикой (`reports/baselines_comparison.csv`)
| Модель | Accuracy | F1-macro | ROC-AUC |
|--------|----------|----------|---------|
| LinearSVC | 0.9167 | 0.9168 | 0.9899 |
| **MLP (наша)** | 0.9111 | 0.9110 | **0.9926** |
| ComplementNB | 0.9111 | 0.9104 | 0.9911 |
| LogisticRegression | 0.9000 | 0.9000 | 0.9899 |
| RandomForest | 0.8000 | 0.8033 | 0.9561 |
| DecisionTree | 0.5667 | 0.5628 | 0.7400 |

### RAG: эмбеддинги vs TF-IDF (`scripts/eval_retrieval.py`, top-6, 11 запросов)
| Ретривер | hit@6 | mean score |
|----------|-------|------------|
| tfidf | 5/11 | 0.077 |
| embedding | **10/11** | **0.227** |

### Новости: 5 источников, база за 3 дня (18–20.12.2026)
| Источник | Новостей |
|----------|----------|
| lenta.ru | 743 |
| kommersant.ru | 421 |
| tass.ru | 100 |
| rg.ru | 99 |
| rbc.ru | 30 |
| **Всего** | **1394** |

По рубрикам: politics 363, other 206, russia 200, world 186, economics 147,
sport 88, media 58, travel 54, science 50, culture 42.

### RAG-статусы
| Статус | Когда |
|--------|-------|
| ok | нашлись новости: ответ + источники |
| no_data | новостей за период/по теме нет: «Не могу ответить…» + даты + что умею |
| low_relevance | новости есть, но не по вопросу |
| out_of_scope | вопрос не про новости («погода», «посоветуй фильм») |

---

## 7. Итог одной строкой

- 4 подсистемы: датасет → нейросеть (MLflow/Registry) → API → агент + RAG.
- 81 тест, 8 инструментов, 3 реализации агента, 5 функций ассистента, 5 СМИ,
  эмбеддинги (Ollama + hashing-фолбэк) с откатом на TF-IDF.
- Всё воспроизводится офлайн на `MockLLM`; с Ollama — связные ответы LLM.

---

## 8. Где лежат скриншоты и результаты

Все картинки для показа — в docs/img/ (18 файлов), ещё сводки — в 
eports/.

| Файл | Что на нём | Когда снято |
|------|-----------|-------------|
| docs/img/ui_01_runs.jpeg | MLflow UI: 5 запусков, сортировка по al_f1_macro | 02.12 |
| docs/img/ui_02_artifacts.jpeg | Артефакты запуска (ROC, матрица ошибок, конфиг) | 02.12 |
| docs/img/ui_03_metrics.jpeg | Метрики по эпохам | 02.12 |
| docs/img/ui_04_datasets.jpeg | Датасет lenta-news-v1 в MLflow | 02.12 |
| docs/img/ui_05_model_version.jpeg | Model Registry: версия 1, стадия Staging | 02.12 |
| docs/img/roc.png | ROC-кривая модели | 02.12 |
| docs/img/cm.png | Матрица ошибок | 02.12 |
| docs/img/training_curves.png | Кривые обучения | 02.12 |
| docs/img/baselines.png | Сравнение с классикой (график) | 02.12 |
| docs/img/architecture.png | Схема архитектуры | 02.12 |
| docs/img/cli_ask_ok.png | CLI: RAG-ответ по спорту | 21.12 |
| docs/img/cli_ask_news.png | CLI: вопрос без рубрики → эмбеддинги | 21.12 |
| docs/img/cli_ask_refuse.png | CLI: «не могу ответить» + список возможностей | 21.12 |
| docs/img/cli_timeline.png | CLI: хронология по дням | 21.12 |
| docs/img/cli_digest.png | CLI: дайджест по рубрике | 21.12 |
| docs/img/cli_compare.png | CLI: сравнение рубрик | 21.12 |
| docs/img/cli_stats.png | CLI: статистика по рубрикам и источникам | 21.12 |
| docs/img/cli_demo.png | CLI: три реализации агента на MockLLM | 21.12 |
| 
eports/agent_demo_json.txt | Лог прогона JSON-агента | — |
| 
eports/runs_summary.csv | Сводка 5 запусков | — |
| 
eports/baselines_comparison.csv | Таблица сравнения с классикой | — |
| 
eports/baselines_roc.png | ROC-график сравнения | — |

В docs/REPORT.docx и docs/OTCHET_PROEKTA.docx картинки уже встроены.

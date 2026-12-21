# Своя ИИ на кастомном датасете

Учебный проект по предмету «Современные технологии». Внутри четыре связанные части:

1. **Кастомный датасет** — 1196 новостей Lenta.ru в 6 рубриках, собранных скриптом.
2. **Своя нейросеть** — двухслойный MLP на PyTorch, которая определяет тему новости,
   с полным MLOps-циклом в MLflow (5 запусков, артефакты, реестр, стадия Staging).
3. **ИИ-агент** — три реализации одного и того же агента (native tool calling, JSON-протокол,
   LangGraph), который пользуется обученной нейросетью как инструментом.
4. **Новостной ассистент (RAG)** — ответы на вопросы по свежим новостям пяти СМИ
   (Lenta.ru, РБК, ТАСС, Коммерсантъ, Российская газета): эмбеддинги, честный отказ
   «не могу ответить», пять функций (ответ, хронология, дайджест, сравнение, статистика).

LLM для агента — через OpenRouter (бесплатные модели с суффиксом `:free`) или
любой другой OpenAI-совместимый шлюз: Cloudflare Workers AI, Ollama, DeepSeek.
Если ключа нет, автоматически включается `MockLLM`, и весь проект работает офлайн.

📖 Подробное описание того, как всё устроено внутри (поток данных, модули, MLflow,
агенты, API, типичные проблемы): **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.
📄 Отчёт о проекте для сдачи (DOCX, PDF, MD): **[docs/OTCHET_PROEKTA.docx](docs/OTCHET_PROEKTA.docx)**.
📄 Пояснительная записка для защиты (DOCX, со схемами и скриншотами): **[docs/REPORT.docx](docs/REPORT.docx)**.
⚡ Шпаргалка на 1 страницу: **[docs/CHEATSHEET.md](docs/CHEATSHEET.md)**.
📘 **Полный пошаговый гайд — от установки до сдачи: [docs/GUIDE.md](docs/GUIDE.md)**.
🖥️ Экскурсия по MLflow UI (куда кликать и что скриншотить): **[docs/MLFLOW_UI_GUIDE.md](docs/MLFLOW_UI_GUIDE.md)**.
🦙 Локальная модель на Ollama (установка без реестра, тайминги, режим JSON): **[docs/OLLAMA_SETUP.md](docs/OLLAMA_SETUP.md)**.
🤖 Логи реальных прогонов агента на локальной модели: **[docs/AGENT_DEMO.md](docs/AGENT_DEMO.md)**.
📰 Новостной ассистент (RAG, эмбеддинги, хронология, дайджест, сравнение рубрик) — **[docs/NEWS_ASSISTANT.md](docs/NEWS_ASSISTANT.md)**.

---

## Результаты

### Своя нейросеть (5 запусков MLflow)

| # | hidden | lr | dropout | batch | best epoch | val F1 | test acc | test F1 | ROC-AUC |
|---|--------|-----|---------|-------|-----------|--------|----------|---------|---------|
| 01 | 256 | 0.0003 | 0.3 | 32 | 18 | **0.9273** | 0.9111 | 0.9110 | 0.9926 |
| 02 | 64 | 0.001 | 0.1 | 16 | 9 | 0.9171 | 0.9111 | 0.9113 | 0.9919 |
| 03 | 256 | 0.001 | 0.3 | 32 | 6 | 0.9112 | 0.9056 | 0.9061 | 0.9928 |
| 04 | 128 | 0.003 | 0.2 | 64 | 9 | 0.9002 | **0.9278** | **0.9277** | 0.9928 |
| 05 | 512 | 0.001 | 0.5 | 32 | 5 | 0.8766 | 0.9000 | 0.9001 | 0.9910 |

Значения `val F1` — те, что видно в MLflow (`val_f1_macro`). Модель для реестра
берётся с лучшей эпохи по этому же критерию, поэтому `best epoch` указан отдельно.

Лучший запуск (по `val_f1_macro`) зарегистрирован как `news-topic-classifier`,
версия **1** переведена в стадию **Staging**.

### Сравнение с классическими алгоритмами

| Модель | Accuracy | F1-macro | ROC-AUC (OvR) |
|--------|----------|----------|----------------|
| LinearSVC | 0.9167 | 0.9168 | 0.9899 |
| **MLP (наша нейросеть, 2 слоя)** | 0.9111 | 0.9110 | **0.9926** |
| ComplementNB | 0.9111 | 0.9104 | 0.9911 |
| LogisticRegression | 0.9000 | 0.9000 | 0.9899 |
| RandomForest | 0.8000 | 0.8033 | 0.9561 |
| DecisionTree | 0.5667 | 0.5628 | 0.7400 |

Нейросеть не проигрывает классике: у неё лучший ROC-AUC, а по accuracy она вторая.
График ROC: `reports/baselines_roc.png`.

### Три реализации агента (один и тот же вопрос)

| Реализация | Инструментов вызвано | Время (MockLLM) | Особенность |
|------------|----------------------|-----------------|-------------|
| Native tool calling | 3 | 0.22 с | модель сама формирует `tool_calls` |
| JSON-протокол | 2 | 0.01 с | работает с любой LLM, нужен `extract_json` |
| LangGraph | 3 | 0.02 с | цикл описан графом состояний |

---

## Структура проекта

```
Neuro/
├── data/
│   ├── news.csv             # кастомный датасет (text, label) — 1196 строк
│   ├── news.db              # SQLite свежих новостей (5 источников, 3 дня)
│   └── raw/news_raw.csv     # сырые данные с ссылками и датами
├── src/
│   ├── config.py            # пути, рубрики, имена экспериментов
│   ├── collect_data.py      # сбор датасета из RSS Lenta.ru
│   ├── data.py              # загрузка и стратифицированное разбиение
│   ├── model.py             # TopicMLP + обёртка для MLflow pyfunc
│   ├── train.py             # 5 запусков, метрики, артефакты, Registry, Staging
│   ├── baselines.py         # LogReg/SVM/деревья/NB vs нейросеть, ROC
│   ├── predict.py           # инференс из консоли
│   ├── api.py               # REST API (FastAPI) над моделью из Registry
│   ├── log_dataset.py       # дописать датасет в существующие запуски
│   ├── news_store.py        # SQLite: 5 источников, поиск с оценкой, timeline
│   ├── embeddings.py        # эмбеддинги: Ollama + hashing-фолбэк, векторный индекс
│   ├── rag.py               # RAG-ядро: ответ, хронология, дайджест, сравнение, статистика
│   ├── news_assistant.py    # CLI новостного ассистента (ask/timeline/digest/compare)
│   ├── tools.py             # 3 базовых инструмента + 5 RAG-инструментов + run_tool
│   ├── llm.py               # OpenAI-совместимый клиент и MockLLM
│   ├── check_llm.py         # проверка подключения LLM
│   ├── agent_native.py      # реализация №1
│   ├── agent_json.py        # реализация №2
│   ├── agent_langgraph.py   # реализация №3
│   └── run_agents.py        # сравнение трёх реализаций
├── docs/                    # ARCHITECTURE, GUIDE, CHEATSHEET, NEWS_ASSISTANT,
│                            # OTCHET_PROEKTA, REPORT.docx и др.
├── tests/                   # 81 тест (агенты + новости + RAG + эмбеддинги)
├── scripts/                 # demo_offline, eval_retrieval, make_otchet, make_report, start_all
├── models/                  # vectorizer.joblib, model.pt, labels.json, config.json, embeddings.npz
├── reports/                 # сводки и графики
├── mlflow.db                # SQLite-хранилище MLflow (запуски, метрики, реестр)
├── .dvc/                    # DVC: версионирование датасета
└── requirements.txt
```

---

## Быстрый старт

```powershell
# 1. Окружение
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Датасет (≈2 минуты, 1200 запросов к Lenta.ru)
# CSV в git не лежит (только указатель DVC), поэтому после клонирования его нужно собрать:
python -m src.collect_data

# 3. Обучение + MLflow (5 запусков, ≈3 минуты на CPU)
python -m src.train

# 4. MLflow UI -> http://127.0.0.1:5000
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Сравнение с классикой
python -m src.baselines

# 6. Инференс
python -m src.predict "Учёные создали новый материал для аккумуляторов"

# 7. REST API над моделью из Registry -> http://127.0.0.1:8000/docs
python -m src.api

# 8. Агенты (все три реализации)
python -m src.run_agents
python -m src.run_agents --impl native "Определи тему новости «...» и найди похожие"

# 9. Проверка подключения LLM
python -m src.check_llm

# 10. Тесты
python -m pytest tests -q

# 11. Новостной ассистент (5 источников + эмбеддинги)
python -m src.news_assistant ingest
python -m src.news_assistant embed
python -m src.news_assistant ask "что там по спорту за три дня" --no-llm
```

> `mlflow ui` — это сервер: команда не «зависает», а работает, пока вы её не остановите
> (Ctrl+C). Порт занят всё это время — это нормально.

---

## Часть 1. MLOps и MLflow — как закрыты критерии

| Критерий | Где |
|----------|-----|
| 3–5 запусков, сортировка по метрике | `src/train.py`, `CONFIGS` — 5 запусков; в UI колонка `val_f1_macro`/`test_acc` |
| Параметры и метрики заполнены | `log_params` (lr, hidden, dropout, batch, weight_decay, признаки TF-IDF) и `log_metrics` по эпохам |
| Дополнительный артефакт | `plots/roc_curve.png`, `plots/confusion_matrix.png`, `config.json`, `classification_report.txt` |
| Тег запуска | `dataset`, `author`, `framework`, `run_index` |
| Лучшая модель в реестре | `mlflow.register_model(...)` → `news-topic-classifier` |
| Стадия Staging | `transition_model_version_stage(stage="Staging")` + алиас `staging` (в MLflow 3 стадии устарели, поэтому дублируем алиасом) |

Ключевые технические моменты:

- `mlflow.pyfunc.log_model(name="model", python_model=NewsTopicModel(...))` — в MLflow 3
  параметр `artifact_path` устарел, используется `name`.
- Модель логируется вместе с TF-IDF-векторизатором внутри обёртки, поэтому из реестра
  её можно применять к сырому тексту, а не к матрице признаков.
- `CrossEntropyLoss` в PyTorch сам делает `log_softmax + NLL`, поэтому `TopicMLP`
  возвращает **логиты без softmax**.
- Сохраняется `state_dict()` (а не объект модели) — как в конспекте про чекпоинты.
- Early stopping по `val_f1_macro`, patience = 8.

Проверка, что модель из реестра реально работает (стадия Staging / алиас `staging`):

```python
import mlflow, pandas as pd
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pyfunc.load_model("models:/news-topic-classifier@staging")
print(model.predict(pd.DataFrame({"text": ["Сборная России выиграла финал по хоккею"]})))
#    label  confidence
# 0  sport      0.7591
```

### Про дрейф данных и CI/CD (теория)

Модель деградирует, когда меняется распределение новостей (новые темы, сленг, события).
Схема: мониторинг метрик и распределения входов → обнаружение дрейфа → переобучение
на свежих данных → новая версия в Registry → Staging → проверка → Production.
`run_index` и версии в Registry позволяют откатиться на предыдущую версию.
Continuous Delivery (кнопка деплоя) отличается от Continuous Deployment (автоматический
деплой после зелёных тестов) — для моделей обычно используют Delivery с ручным gate.

---

## Часть 2. Кастомный датасет

**Что это.** 1196 новостей Lenta.ru, 6 рубрик: `sport`, `science`, `culture`,
`economics`, `media`, `travel` (≈200 на класс).

**Почему кастомный.** Данные собраны своим скриптом из открытых RSS: заголовок +
первые два абзаца статьи. Метка — рубрика сайта, поэтому ручная разметка не нужна,
а классы сбалансированы.

**Как собирается.** `src/collect_data.py`:
RSS → `parse_rss_items` → параллельная загрузка статей (8 потоков) →
`extract_lead` (абзацы `p.topic-body__content-text`) → очистка от HTML →
дедупликация по ссылке и заголовку → `data/news.csv`.

**Ограничения.** RSS отдаёт максимум 200 новостей на рубрику (пагинация `?page=`
не работает), поэтому датасет ~1.2 тыс. примеров, а не 3 тыс.
Данные используются только в учебных целях.

**Пример строки.** `text` — заголовок + лид, `label` — рубрика:

| text | label |
|------|-------|
| Олимпийскую чемпионку в марафоне дисквалифицировали на три года за допинг. Олимпийская чемпионка… | sport |
| Ученые создали новый материал для аккумуляторов электромобилей. Исследователи из… | science |
| Центробанк повысил ключевую ставку. Регулятор объяснил решение ростом инфляции… | economics |

Полные данные — `data/news.csv` (колонки `id`, `text`, `label`).

**Версионирование данных.** Датасет добавлен в DVC (`data/news.csv.dvc`), чтобы
не хранить CSV в git. Remote не настроен: файл легко восстановить скриптом
`collect_data.py`, а `.dvc/cache` хранит локальную копию.

```powershell
dvc init
dvc add data/news.csv
git add data/news.csv.dvc data/.gitignore
```

---

## Часть 3. ИИ-агент

### Инструменты (3 базовых + 5 новостных RAG)

| Инструмент | Что делает | Реализация |
|------------|-----------|------------|
| `classify_text(text)` | тема новости + confidence + top-3 | **наша обученная нейросеть** |
| `search_news(query, k)` | похожие новости из корпуса | TF-IDF + косинусное сходство |
| `news_stats(topic)` | сколько новостей по темам | pandas по датасету |
| `ask_news(question)` | RAG-ответ по свежим новостям или честное «не знаю» | `rag.answer_question` |
| `get_timeline(rubric)` | хронология свежих новостей по дням | `rag.build_timeline` |
| `topic_digest(rubric)` | дайджест по рубрике | `rag.digest_by_topic` |
| `compare_topics(rubrics)` | сравнить две рубрики | `rag.compare_topics` |
| `news_db_stats()` | что есть в базе свежих новостей | `rag.get_stats` |

RAG-поиск идёт через эмбеддинги (`src/embeddings.py`: Ollama `nomic-embed-text`
или офлайн-фолбэк feature hashing) с откатом на TF-IDF; новости собираются из
5 СМИ (Lenta.ru, РБК, ТАСС, Коммерсантъ, Российская газета).

Схемы инструментов лежат в `TOOL_SCHEMAS` (формат JSON Schema / OpenAI tools).
`run_tool()` **никогда не бросает исключение**: любая ошибка возвращается строкой,
и агент может её обработать (проверено тестом `test_native_agent_unknown_tool_is_fed_back_to_llm`).

### Реализация №1 — native tool calling (`src/agent_native.py`)

Ручной цикл из методички:

1. system-промпт + вопрос + `TOOL_SCHEMAS`;
2. `llm.chat(messages, tools=...)`;
3. если есть `tool_calls` — выполняем каждый, добавляем в историю сообщение
   `{"role": "tool", "tool_call_id": ..., "content": ...}`;
4. повторяем, пока модель не вернёт обычный ответ или не кончится лимит шагов.

Логика шага видна в консоли: `[native][step 1] tool=classify_text args={...}`.

### Реализация №2 — JSON-протокол (`src/agent_json.py`)

Работает даже с моделями без tool calling. Модель обязана вернуть
`{"action": "classify_text|search_news|news_stats|final", "input": "...", "answer": "..."}`.
Ответ проходит через `extract_json` (`re.search(r"{.*}", text, re.DOTALL)`), поэтому
JSON можно достать из markdown-блока или текста вокруг. При ошибке парсинга агент
пишет модели «верни чистый JSON» и продолжает цикл.

### Реализация №3 — LangGraph (`src/agent_langgraph.py`)

Тот же цикл, но состояние и переходы описаны графом:

```
START → agent → (есть tool_calls?) → tools → agent → ... → END
```

`AgentState` хранит `messages` и `steps` (аккумуляторы через `Annotated[list, add]`),
`MemorySaver` — чекпоинтер, `recursion_limit` ограничивает число шагов.

### LLM через OpenRouter

```powershell
copy .env.example .env
# вписать ключ с https://openrouter.ai/keys (бесплатный)
python -m src.run_agents
```

- Модель можно задать явно: `OPENROUTER_MODEL=deepseek/deepseek-r1:free`.
- Если не задана, `ChatAPILLM._pick_free_model()` запрашивает `/models`,
  фильтрует `:free` + поддержку `tools` и кеширует выбор в `models/llm_model.json`.
- **Если OpenRouter отвечает 403** — это блокировка по региону, нужен VPN
  (в системе есть Hiddify). Код выводит понятную подсказку.
- Без ключа включается `MockLLM`: детерминированная заглушка, которая имитирует
  tool calling и JSON-ответы. На ней работают все тесты и демо.

### Бесплатные DeepSeek: какой провайдер выбрать

Клиент универсальный (любой OpenAI-совместимый API), поэтому провайдер меняется
тремя строками в `.env`.

| Провайдер | Бесплатно | Нужен VPN из РФ | Модель |
|-----------|-----------|-----------------|--------|
| Cloudflare Workers AI | да, 10 000 neurons/день, без карты | нет (проверено, доступен) | `@cf/deepseek-ai/deepseek-r1-distill-qwen-32b` |
| Ollama (локально) | да, без лимитов, офлайн | не нужен интернет | `deepseek-r1:7b` |
| OpenRouter `:free` | да (50 запросов/день) | да (403 по региону) | `deepseek/deepseek-r1:free` |
| DeepSeek официальный | нет, но дешёвый ($0.15/1M вход) | нет (проверено, доступен) | `deepseek-flash` |
| OpenCode Console `deepseek-v4.1-flash-free` | да, но только внутри OpenCode | — | из скрипта даёт 429 |

> GitHub Models (PAT + `models:read`, ~50 запросов/день) **выключен 30 июля
> 2026 года** — каталог, inference API и playground закрыты, `models.github.ai`
> отвечает заглушкой. Эта опция больше недоступна.

#### Ollama без `ollama pull` (если реестр заблокирован)

В РФ `registry.ollama.ai` часто отдаёт `TLS handshake timeout` или
`Connection was reset`. Тогда модель скачивается как GGUF с Hugging Face и
импортируется вручную:

```powershell
# 1. Сам Ollama — zip-сборка, без установщика и UAC
curl.exe -L -o "$env:TEMP\ollama.zip" https://ollama.com/download/ollama-windows-amd64.zip
tar.exe -xf "$env:TEMP\ollama.zip" -C "$env:LOCALAPPDATA\Programs\Ollama"

# 2. Модель: DeepSeek R1 Distill Qwen 7B, Q4_K_M, ~4.7 ГБ
curl.exe -L -o "$env:TEMP\deepseek-r1-7b.gguf" `
  "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"

# 3. Импорт под именем deepseek-r1:7b (шаблон чата — ollama\Modelfile.deepseek-r1-7b)
ollama create deepseek-r1:7b -f ollama\Modelfile.deepseek-r1-7b

# 4. Запуск сервера и проверка
Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList 'serve' -WindowStyle Hidden
python -m src.check_llm
```

Пример для Cloudflare Workers AI:

```powershell
# Account ID: панель Cloudflare -> Workers & Pages -> Account ID
# Токен: My Profile -> API Tokens -> Create Token -> шаблон "Workers AI"
LLM_API_KEY=ваш_токен
LLM_BASE_URL=https://api.cloudflare.com/client/v4/accounts/ВАШ_ACCOUNT_ID/ai/v1
LLM_MODEL=@cf/deepseek-ai/deepseek-r1-distill-qwen-32b
```

Проверить подключение:

```powershell
python -m src.run_agents --impl json "Определи тему новости «Учёные создали аккумулятор»"
```

Если модель не умеет native tool calling, используйте `--impl json` — он работает
с любой моделью. Для Ollama на слабом CPU берите `deepseek-r1:1.5b` и тоже JSON-режим.

### Тесты

```powershell
python -m pytest tests -q     # 17 passed
```

Покрыто: `extract_json` на трёх форматах, ошибки инструментов, лимит итераций,
неизвестный инструмент, составной запрос с двумя инструментами, битый JSON,
LangGraph-граф, офлайн-LLM.

---

## Где в MLflow лежит датасет

В каждом запуске эксперимента есть:

- **Datasets** — `lenta-news-v1` (train-часть, контекст `training`); логируется
  через `mlflow.log_input(mlflow.data.from_pandas(...))` в `src/train.py`;
- **Artifacts → dataset/news.csv** — сам файл с колонками `id,text,label`.

Если запуски старые (созданы до появления логирования датасета), дописать его
без переобучения:

```powershell
python -m src.log_dataset
```

## REST API над моделью

`src/api.py` поднимает FastAPI и грузит модель **из Model Registry** по алиасу
`staging` (не из `models/*.pt`), то есть с сервисом работает именно та версия,
которая помечена в реестре.

```powershell
python -m src.api                 # http://127.0.0.1:8000/docs
python -m src.api --port 8080
$env:MODEL_URI = "models:/news-topic-classifier/2"   # конкретная версия вместо алиаса
```

Эндпоинты:

| Метод | Путь | Назначение |
|-------|------|------------|
| GET | `/health` | живость + какой `model_uri` загружен |
| GET | `/labels` | список классов |
| POST | `/predict` | классификация одного или списка текстов |

```powershell
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" `
     -d '{\"text\": \"Сборная России выиграла матч со счётом 3:1\"}'
```

Ответ:

```json
[{"label": "sport", "confidence": 0.7957,
  "top3": [{"label": "sport", "confidence": 0.7957},
           {"label": "culture", "confidence": 0.0551},
           {"label": "media", "confidence": 0.0456}]}]
```

Модель прогревается на старте (`lifespan`), поэтому первый запрос не ждёт
импорт torch: холодный старт ~30–60 с, ответ после него ~0.01 с.

Альтернатива одной командой (сервер самого MLflow, контракт `/invocations`):

```powershell
mlflow models serve -m "models:/news-topic-classifier@staging" --port 5001 --env-manager local
```

## Что можно улучшить

- Больше данных и классов сложнее (другие RSS уже подключены — 5 СМИ, можно добавить Habr, 3DNews).
- Язык модели для эмбеддингов (запущенная Ollama `nomic-embed-text`) вместо hashing-фолбэка.
- Векторная БД (FAISS/Chroma) вместо numpy-поиска по косинусу.
- MLflow Tracing для шагов агента (`mlflow.trace`) и Evaluation.
- Docker-образ + CI (GitHub Actions) с прогоном `pytest` и `train`.

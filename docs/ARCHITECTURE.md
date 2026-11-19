# Устройство проекта: как всё работает внутри

Документ для защиты и для себя: что за чем идёт, из каких файлов состоит система,
где что хранится и почему сделано именно так.

Короткая версия — в `README.md`, здесь — детали.

---

## 1. Общая картина

```mermaid
flowchart LR
    A[Lenta.ru RSS<br/>6 рубрик] -->|collect_data.py| B[data/raw/news_raw.csv]
    B -->|clean + dedup| C[data/news.csv<br/>1196 строк]
    C -->|dvc add| D[data/news.csv.dvc<br/>версия датасета]
    C -->|data.py: 70/15/15| E[train / val / test]
    E -->|TF-IDF + TopicMLP| F[train.py<br/>5 запусков]
    F -->|метрики, артефакты| G[(MLflow<br/>mlflow.db + mlartifacts)]
    F -->|лучший val_f1| H[Model Registry<br/>news-topic-classifier v1<br/>Staging]
    H -->|models:/...@staging| I[api.py<br/>REST /predict]
    H -->|pyfunc predict| J[Агент<br/>native / json / langgraph]
    K[LLM: OpenRouter /<br/>GitHub / Cloudflare / Ollama] -->|tool calls| J
    J -->|3 инструмента| L[tools.py:<br/>classify / search / stats]
    L -->|локальные артефакты| M[models/<br/>model.pt, vectorizer.joblib]
```

Главная идея: **одна обученная модель используется в двух местах** — как сервис
(API) и как инструмент агента. Агент не «знает» темы новостей сам, он спрашивает
нашу нейросеть через `classify_text`.

---

## 2. Датасет

### Откуда данные

`src/collect_data.py`:

1. `RUBRICS` в `src/config.py` — 6 рубрик Lenta.ru и их RSS-адреса:

   | label | источник |
   |---|---|
   | sport | `lenta.ru/rss/news/sport` |
   | science | `lenta.ru/rss/news/science` |
   | culture | `lenta.ru/rss/news/culture` |
   | economics | `lenta.ru/rss/news/economics` |
   | media | `lenta.ru/rss/news/media` |
   | travel | `lenta.ru/rss/news/travel` |

2. `fetch()` — запрос с User-Agent, 3 попытки, таймаут 25 с.
3. `parse_rss_items()` — разбор `<item>`: ссылка, заголовок, дата.
4. Для каждой ссылки `extract_lead()` открывает статью и берёт первые **2 абзаца**
   (`<p class="topic-body__content-text">`, максимум 600 символов).
5. `clean_text()` — снятие HTML, схлопывание пробелов.
6. Фильтры: `MIN_TEXT_LEN = 40` символов, дедупликация по тексту,
   `MAX_ITEMS_PER_RUBRIC = 200`.

Почему только 200 на рубрику: пагинация RSS Lenta не работает (`?page=2` отдаёт тот
же список), а других источников с готовыми рубриками в этой сети нет
(RIA отдаёт 404). Итого 1196 примеров — достаточно для демонстрации цикла.

### Формат

`data/news.csv`:

| колонка | смысл |
|---|---|
| `id` | номер записи |
| `text` | заголовок + лид (первые 2 абзаца) |
| `label` | метка класса (одна из 6 рубрик) |

`data/raw/news_raw.csv` — то же плюс `url` и `published`, для аудита.

### Версионирование

DVC: `dvc init`, затем `dvc add data/news.csv` → появился `data/news.csv.dvc`
(хеш + размер), сам CSV в `.gitignore`. Так в git хранится версия данных, а не
гигабайты.

### Разбиение

`src/data.py::split_dataset(df)` — стратифицированно 70/15/15, `random_state=42`:

- train ≈ 836, val ≈ 180, test ≈ 180;
- стратификация гарантирует те же пропорции классов в каждой части.

---

## 3. Модель

`src/model.py`:

```text
text ──TF-IDF (30k признаков, 1–2 граммы)──► [n_features]
     ──Linear(n_features, hidden)──► ReLU ──Dropout──► Linear(hidden, 6)──► логиты
```

- `TopicMLP` — ровно 2 линейных слоя, как требуется в задании («нейросеть 2 слоя»).
- На выходе **логиты без softmax**: `nn.CrossEntropyLoss` сам внутри делает
  `log_softmax + NLLLoss`; softmax добавляется только при инференсе.
- `NewsTopicModel` — обёртка `mlflow.pyfunc.PythonModel`: внутри лежит
  векторизатор + `state_dict` + список классов. Благодаря ей модель в реестре
  принимает **сырой текст**, а не матрицу признаков.

Почему TF-IDF, а не трансформер: обучение на CPU за минуты, модель 9 МБ,
и по качеству на этом корпусе она не проигрывает классике (см. таблицу в README).
Трансформер (ruBERT) потребовал бы GPU и на 1.2 тыс. примеров переобучился бы.

### Почему `state_dict`, а не `torch.save(model)`

По конспекту: `torch.save(model.state_dict())` хранит только тензоры.
Для загрузки нужен тот же класс и те же гиперпараметры (`hidden`, `dropout`,
`num_features`) — они лежат в `models/config.json`.

---

## 4. Обучение и MLflow

`src/train.py`, `python -m src.train`. Пять конфигураций из `CONFIGS`
(lr, hidden, dropout, batch_size, weight_decay, epochs).

Внутри каждого запуска:

| Что | Чем |
|---|---|
| параметры | `log_params` (гиперпараметры + параметры TF-IDF) |
| метрики по эпохам | `log_metrics(..., step=epoch)`: train_loss, val_loss, val_acc, val_f1_macro |
| итоговые метрики | test_acc, test_f1_macro, test_roc_auc_ovr, best_epoch |
| теги | `dataset=lenta-news-v1`, `author`, `framework=pytorch`, `run_index` |
| датасет | `log_input(from_pandas(...))` + `dataset/news.csv` в артефактах |
| графики | `plots/roc_curve.png`, `plots/confusion_matrix.png` |
| прочее | `config.json`, `classification_report.txt` |
| сама модель | `mlflow.pyfunc.log_model(..., name="model")` |

Ранняя остановка: `patience = 8` эпох без роста `val_f1_macro`; сохраняется
лучшая эпоха, а не последняя.

### Где что лежит физически

| Хранилище | Путь |
|---|---|
| метаданные, метрики, параметры, реестр | `mlflow.db` (SQLite) |
| артефакты и веса моделей | `mlartifacts/` (file store рядом с БД) |
| Tracking URI | `sqlite:///.../mlflow.db` из `src/config.py` |

### Датасеты в MLflow 3: два разных места

Это главный источник путаницы в UI:

| Где | Что это | Наш проект |
|---|---|---|
| запуск → **Artifacts → dataset/news.csv** и блок Datasets у запуска | входные данные обучения, привязанные к конкретному run (`log_input`) | 1196 строк train-части в каждом из 5 запусков |
| эксперимент → вкладка **Datasets** (слева) | *evaluation*-датасеты для оценки LLM-приложений (отдельная сущность MLflow 3) | датасет `news`: 1196 записей `{inputs.text, expectations.label}`, заполняется `python -m src.fill_dataset` |

Поэтому пустая вкладка **Datasets** ничего не значит: обучающие данные лежат в
запусках. Если нужно, чтобы она была заполнена, — создайте датасет в UI и
запустите `python -m src.fill_dataset` (скрипт идемпотентный).

### Реестр

После цикла выбирается запуск с максимальным `val_f1_macro` и:

1. `mlflow.register_model("runs:/<id>/model", "news-topic-classifier")` → версия;
2. `transition_model_version_stage(..., "Staging")` — стадия из методички;
3. дополнительно алиас `staging` и тег `stage`, потому что в MLflow 3 стадии
   объявлены устаревшими, а алиасы — новый способ (работают оба).

Обращаться к модели:

```python
mlflow.pyfunc.load_model("models:/news-topic-classifier@staging")  # по алиасу
mlflow.pyfunc.load_model("models:/news-topic-classifier/1")        # по версии
```

---

## 5. Агент

### Инструменты (`src/tools.py`)

| Инструмент | Аргумент | Что делает |
|---|---|---|
| `classify_text(text)` | текст новости | наша нейросеть → тема + уверенность + top-3 |
| `search_news(query, k=3)` | запрос | TF-IDF + косинусное сходство по корпусу → похожие заголовки |
| `news_stats(topic="")` | тема или пусто | сколько новостей по теме, средняя длина |

- `TOOLS` — словарь имя → функция, `TOOL_SCHEMAS` — JSON Schema для native
  tool calling.
- `run_tool(name, args)` — **никогда не бросает исключение**: ловит всё и
  возвращает строку `"Ошибка инструмента ...: ..."`, чтобы модель могла
  исправиться. `run_tool_json(name, input_value)` — то же для JSON-режима, где
  аргумент приходит строкой.
- Данные берутся из `models/*` (локальные артефакты), а не из MLflow: агент
  работает, даже если сервер MLflow не запущен.

### Три реализации одного поведения

| Файл | Протокол | Как устроено |
|---|---|---|
| `agent_native.py` | native tool calling | `llm.chat(messages, tools=TOOL_SCHEMAS)` → `response.tool_calls` → выполняем → добавляем `role="tool"` с `tool_call_id` → повторяем, пока tool_calls не опустеют |
| `agent_json.py` | JSON в тексте | системный промпт требует `{"action":"search\|calc\|final","input":...,"answer":...}`; ответ парсится `extract_json` (`re.search(r"{.*}", DOTALL)`); история — строкой; при битом JSON модель просят повторить |
| `agent_langgraph.py` | граф | `StateGraph`: узел `agent` (LLM) → условное ребро `tools` (выполнение) или `END`; состояние `AgentState(messages, steps, iterations)`, `MemorySaver`, `recursion_limit=2*max+2` |

У всех одинаковый контракт: `run_agent_*(query, max_iterations=6, verbose=True) ->
{"answer": str, "steps": [...], "implementation": str}`.

Запуск и сравнение:

```powershell
python -m src.run_agents                       # все три
python -m src.run_agents --impl json "вопрос"  # конкретная
```

`run_agents.py` замеряет время, число шагов и печатает сравнительную таблицу.

### Откуда берётся LLM (`src/llm.py`)

```
LLM_API_KEY есть? ──да──► ChatAPILLM (OpenAI-совместимый /chat/completions)
        │
        └─нет─► LLM_BASE_URL локальный (localhost)? ──да──► ChatAPILLM без ключа (Ollama)
                                        └─нет──► MockLLM (офлайн)
```

- Переменные: `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` (старые имена
  `OPENROUTER_*` тоже читаются).
- Если `LLM_MODEL` не задан, клиент скачивает `/models`, фильтрует id со словом
  `free`, ранжирует по семействам (`deepseek`, `qwen`, `llama`, ...) и поддержке
  tools; выбор кешируется в `models/llm_model.json` по `base_url`.
- Понятные ошибки: 429 — лимит бесплатных запросов, 401/403 — ключ/регион
  (OpenRouter блокирует по IP, нужен VPN), 404 — модель не найдена.
- `MockLLM` воспроизводит **оба** протокола (native и JSON), поэтому тесты и
  демонстрация работают без интернета.

---

## 6. REST API

`src/api.py` (FastAPI + uvicorn):

- на старте (`lifespan`) грузит `models:/news-topic-classifier@staging` — то есть
  ровно ту версию, что в реестре;
- `GET /health` — статус и какой `model_uri` загружен;
- `GET /labels` — классы;
- `POST /predict` — `{"text": "..."}` или `{"text": ["...", "..."]}` →
  `label`, `confidence`, `top3`.

Прогрев на старте нужен потому, что импорт torch + чтение весов занимают
30–60 с на этой машине; после прогрева ответ ~0.01 с.

Переопределение модели: `$env:MODEL_URI="models:/news-topic-classifier/2"`.

Альтернатива без своего кода — сервер MLflow:
`mlflow models serve -m "models:/...@staging" --port 5001 --env-manager local`
(контракт `/invocations`).

---

## 7. Тесты

`tests/test_agents.py`, 17 тестов, `python -m pytest tests -q`.

Проверяется: `extract_json` на трёх форматах, ошибки инструментов не ломают цикл,
лимит итераций, неизвестный инструмент, составной запрос с двумя инструментами,
битый JSON, работа LangGraph-графа, `MockLLM` без сети.

---

## 8. Тонкости окружения (Windows)

| Симптом | Причина | Решение |
|---|---|---|
| В консоли кракозябры вместо русского | консоль в cp1251 | `$env:PYTHONIOENCODING="utf-8"` перед запуском |
| `mlflow ui` «висит» | это сервер, так и должно быть | оставить / `Ctrl+C` / запускать отдельным окном |
| UI пустой, в консоли ошибки .js | Windows отдаёт `.js` как `text/plain` | исправлен ключ реестра `HKCU\Software\Classes\.js` → `text/javascript`; открывать `http://localhost:5000` |
| Первый запрос к API 60 с | torch + веса с медленного диска | прогрев в `lifespan` (уже сделан) |
| Модель в реестре не грузится | не запущен/не тот tracking URI | `mlflow.set_tracking_uri("sqlite:///.../mlflow.db")` |
| Порты заняты | висят старые процессы | `Get-NetTCPConnection -State Listen -LocalPort 5000,8000` → `Stop-Process -Id <PID>` |

---

## 9. Шпаргалка команд

```powershell
.\.venv\Scripts\Activate.ps1

python -m src.collect_data        # собрать датасет
python -m src.train              # 5 запусков + Registry + Staging
python -m src.log_dataset        # дописать датасет в старые запуски
python -m src.baselines          # сравнение с классикой
python -m src.predict "текст"    # инференс из консоли
python -m src.api                # REST API :8000 (/docs)
python -m src.run_agents         # три агента
python -m src.check_llm          # проверить LLM-провайдера
python -m pytest tests -q        # тесты

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## 10. Вероятные вопросы на защите

**Почему метки не размечены руками?**
Рубрика Lenta.ru — это и есть разметка: новость из раздела «Спорт» почти всегда
про спорт. Ошибки разметки есть, но их доля мала и видна в матрице ошибок.

**Почему датасет «кастомный», если он собран из открытого источника?**
Кастомный = собранный под задачу своим скриптом, с собственной схемой, очисткой и
версией в DVC, а не готовый benchmark вроде IMDB.

**Зачем MLflow, если метрики можно печатать в консоль?**
Воспроизводимость: у каждого запуска сохранены параметры, метрики, артефакты и
сама модель; лучший запуск находится в один клик, а версия модели проходит стадии
Staging/Production.

**Что такое дрейф данных и что с ним делать?**
Распределение входящих текстов меняется (новые темы, сленг), качество падает.
Мониторим уверенность и долю ошибок → переобучаем на свежих данных → новая версия
в реестре → деплой.

**Почему у агента три реализации?**
Чтобы показать разницу между native tool calling (модель сама формирует вызов),
текстовым JSON-протоколом (работает с любой моделью) и фреймворком (LangGraph
описывает цикл графом). Поведение и результат одинаковые.

**Что будет, если инструмент упадёт?**
`run_tool` вернёт текст ошибки как результат инструмента, агент увидит его и
попробует другой аргумент или другой инструмент; цикл не падает.

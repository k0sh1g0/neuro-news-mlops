"""Генерация итогового отчёта для сдачи: docs/OTCHET_PROEKTA.md.

Пишет отчёт в строгом «сухом» стиле (только факты и разбор, без «было/стало»),
собирает живой результат тестов и примера запроса, подставляет имя автора.

Запуск из корня:
    .venv\\Scripts\\python.exe scripts\\make_otchet.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
OUT = ROOT / "docs" / "OTCHET_PROEKTA.md"

AUTHOR = "Кошевой Игорь"


def run(*args: str, timeout: int = 900) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [str(PY), *args], cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout, env=env,
    )
    return (proc.stdout or "") + (proc.stderr or "")


def first_lines(text: str, n: int) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if any(ln.strip() == "Ссылки:" for ln in lines[: n + 2]):
        cut: list[str] = []
        for ln in lines:
            if ln.strip() == "Ссылки:":
                break
            cut.append(ln)
        return "\n".join(cut[:n])
    return "\n".join(lines[:n])


def main() -> None:
    tests = run("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider")
    m = re.search(r"(\d+) passed", tests)
    n_passed = m.group(1) if m else "?"
    ask_ok = run("-m", "src.news_assistant", "ask", "что там по спорту за три дня", "--no-llm")
    ask_refuse = run("-m", "src.news_assistant", "ask", "какая завтра погода в Москве", "--no-llm")
    eval_out = run("scripts/eval_retrieval.py")

    doc = f"""# Отчёт о проекте: «Своя ИИ на кастомном датасете»

**Автор: {AUTHOR}**
**Предмет:** «Современные технологии»

---

## 1. Назначение и состав проекта

Проект — учебный сквозной конвейер машинного обучения по предмету
«Современные технологии»: от сбора данных до работающего сервиса. В репозитории
четыре взаимодействующие подсистемы:

1. **Данные** — собственный датасет новостей Lenta.ru (1196 записей, 6 рубрик),
   собирается скриптом из RSS.
2. **Модель** — собственная нейросеть (TF-IDF + двухслойный MLP на PyTorch),
   классифицирует новость по рубрике. Эксперименты, метрики, артефакты и
   реестр моделей ведутся в MLflow.
3. **Сервис** — REST API (FastAPI) и консольный инференс, модель загружается из
   MLflow Model Registry по алиасу `staging`.
4. **ИИ-агент и RAG-система** — агент в трёх реализациях (native tool calling,
   JSON-протокол, LangGraph) с набором инструментов; поверх него — новостной
   ассистент с поиском по свежим новостям пяти СМИ (Lenta.ru, РБК, ТАСС,
   Коммерсантъ, Российская газета), эмбеддингами и пятью функциями.

Общая схема:

```
датасет news.csv ──► TF-IDF ──► TopicMLP ──► MLflow (5 запусков, Registry, Staging)
                                                │
RSS 5 СМИ ──► SQLite news.db ──► эмбеддинги ──► RAG (rag.py) ──► ответ / отказ
                                     │
                              инструменты агента (tools.py) ──► агент (3 реализации)
```

---

## 2. Данные

**Источник.** RSS-ленты Lenta.ru по шести рубрикам: `sport`, `science`, `culture`,
`economics`, `media`, `travel`. Скрипт `src/collect_data.py`: RSS → заголовок +
первые два абзаца статьи → очистка от HTML → дедупликация по ссылке и
заголовку → `data/news.csv` (колонки `id`, `text`, `label`).

**Объём и баланс.** 1196 записей, примерно по 200 на класс. Метка класса =
рубрика сайта-источника, ручная разметка не используется.

**Разбиение.** Стратифицированное: 70% train, 15% validation, 15% test
(≈837 / 179 / 180 записей), `random_state=42` (`src/data.py`).

**Версионирование.** Датасет учтён в DVC (`data/news.csv.dvc`); сырые данные с
ссылками и датами — `data/raw/news_raw.csv`.

**Ограничения.** RSS отдаёт до 200 записей на рубрику, поэтому датасет ~1,2 тыс.
записей. Данные используются только в учебных целях.

---

## 3. Модель

**Признаки.** TF-IDF: `analyzer="word"`, `ngram_range=(1, 2)`, `min_df=2`,
`max_features=30000`, `sublinear_tf=True` (обучается на train, применяется
ко всем частям).

**Архитектура** (`TopicMLP`, `src/model.py`):

```
Linear(in_features → hidden) → ReLU → Dropout(p) → Linear(hidden → 6) → логиты
```

Два линейных слоя. На выходе — логиты без softmax: `CrossEntropyLoss` в PyTorch
сама применяет `log_softmax + NLL`.

**Обучение.** Adam, `weight_decay`, `batch_size` и `lr` — из конфигурации;
early stopping по `val_f1_macro`, patience = 8 эпох; сохраняется лучший по
валидации `state_dict`. Случайность зафиксирована (`RANDOM_SEED = 42`).

**Обёртка для MLflow.** `NewsTopicModel` — `mlflow.pyfunc.PythonModel`:
внутри хранит векторизатор, веса и список меток; метод `predict` принимает
DataFrame с колонкой `text` и возвращает `label` и `confidence`. Модель
логируется в реестр вместе с векторизатором.

---

## 4. Эксперименты в MLflow

Эксперимент `news-topic-classifier`, хранилище — `mlflow.db` (SQLite),
интерфейс: `mlflow ui --backend-store-uri sqlite:///mlflow.db` →
http://127.0.0.1:5000.

**Пять запусков** (`CONFIGS` в `src/train.py`):

| # | hidden | lr | dropout | batch | best epoch | val F1 | test acc | test F1 | ROC-AUC |
|---|--------|-----|---------|-------|-----------|--------|----------|---------|---------|
| 01 | 256 | 0.0003 | 0.3 | 32 | 18 | **0.9273** | 0.9111 | 0.9110 | 0.9926 |
| 02 | 64 | 0.001 | 0.1 | 16 | 9 | 0.9171 | 0.9111 | 0.9113 | 0.9919 |
| 03 | 256 | 0.001 | 0.3 | 32 | 6 | 0.9112 | 0.9056 | 0.9061 | 0.9928 |
| 04 | 128 | 0.003 | 0.2 | 64 | 9 | 0.9002 | **0.9278** | **0.9277** | 0.9928 |
| 05 | 512 | 0.001 | 0.5 | 32 | 5 | 0.8766 | 0.9000 | 0.9001 | 0.9910 |

**Что логируется в каждом запуске:**

- параметры: `lr`, `hidden`, `dropout`, `epochs`, `batch_size`, `weight_decay`,
  параметры векторизатора;
- метрики по эпохам: loss, accuracy, `f1_macro`, `roc_auc_ovr` на train/val;
- артефакты: `plots/roc_curve.png`, `plots/confusion_matrix.png`, `config.json`,
  `classification_report.txt`, датасет `dataset/news.csv` через
  `mlflow.log_input(mlflow.data.from_pandas(...))`;
- теги запуска: `dataset`, `author`, `framework`, `run_index`.

**Выбор модели.** Модель для реестра выбирается по `val_f1_macro` (запуск 01,
0.9273), тестовая выборка используется только для независимой оценки.
Лучший запуск зарегистрирован как `news-topic-classifier`, версия 1 переведена
в стадию **Staging** и дополнительно помечена алиасом `staging` (в MLflow 3
стадии устарели).

**Сводные файлы:** `reports/runs_summary.csv`,
`reports/baselines_comparison.csv`, графики в `reports/`.

---

## 5. Сравнение с классическими алгоритмами

Те же TF-IDF-признаки, те же разбиения (`src/baselines.py`):

| Модель | Accuracy | F1-macro | ROC-AUC (OvR) |
|--------|----------|----------|----------------|
| LinearSVC | 0.9167 | 0.9168 | 0.9899 |
| **MLP (наша нейросеть, 2 слоя)** | 0.9111 | 0.9110 | **0.9926** |
| ComplementNB | 0.9111 | 0.9104 | 0.9911 |
| LogisticRegression | 0.9000 | 0.9000 | 0.9899 |
| RandomForest | 0.8000 | 0.8033 | 0.9561 |
| DecisionTree | 0.5667 | 0.5628 | 0.7400 |

Вывод: MLP не проигрывает классике — лучший ROC-AUC среди всех моделей, по
accuracy вторая после LinearSVC; деревья заметно слабее. График ROC —
`reports/baselines_roc.png`, сравнение — `docs/img/baselines.png`.

---

## 6. Сервис

**Консольный инференс:**

```powershell
python -m src.predict "Учёные создали новый материал для аккумуляторов"
```

**REST API** (`src/api.py`): FastAPI, модель загружается при старте из
Model Registry по `models:/news-topic-classifier@staging` (переопределяется
переменной `MODEL_URI`).

| Метод | Путь | Назначение |
|-------|------|------------|
| GET | `/health` | живость и какой `model_uri` загружен |
| GET | `/labels` | список классов |
| POST | `/predict` | классификация одного текста или списка текстов |

Запуск: `python -m src.api` → http://127.0.0.1:8000/docs. Модель
прогревается в `lifespan`, поэтому первый запрос не ждёт загрузку torch.

---

## 7. ИИ-агент

**Три реализации одного агента:**

| Реализация | Механизм | Файл |
|------------|----------|------|
| Native tool calling | модель возвращает `tool_calls`, цикл выполняет инструменты и кладёт результаты в `role=tool` | `src/agent_native.py` |
| JSON-протокол | модель возвращает `{{"action": "...", "input": "..."}}`, JSON извлекается из текста (`extract_json`) | `src/agent_json.py` |
| LangGraph | тот же цикл описан графом состояний `agent → tools → agent`, `MemorySaver`, `recursion_limit` | `src/agent_langgraph.py` |

У всех трёх общий набор инструментов (`src/tools.py`, схемы — `TOOL_SCHEMAS`):

| Инструмент | Назначение |
|------------|------------|
| `classify_text(text)` | тема новости нашей обученной нейросетью + top-3 |
| `search_news(query, k)` | похожие новости датасета (TF-IDF + косинус) |
| `news_stats(topic)` | распределение новостей датасета по темам |
| `ask_news(question)` | RAG-ответ по свежим новостям |
| `get_timeline(rubric)` | хронология событий по дням |
| `topic_digest(rubric)` | дайджест по рубрике |
| `compare_topics(rubrics)` | сравнение двух рубрик |
| `news_db_stats()` | что есть в базе свежих новостей |

`run_tool()` не выбрасывает исключений: любая ошибка или неизвестный инструмент
возвращаются строкой, которую агент обрабатывает.

**LLM-клиент** (`src/llm.py`): любой OpenAI-совместимый endpoint (OpenRouter,
Cloudflare Workers AI, Ollama, DeepSeek); без ключа и без Ollama работает
детерминированная заглушка `MockLLM`, на которой проходят тесты и офлайн-демо.

---

## 8. Новостной ассистент (RAG)

### 8.1 Данные: пять источников

`src/news_store.py`: `GENERAL_FEEDS` — RSS-ленты Lenta.ru, РБК, ТАСС,
Коммерсанта, Российской газеты. Сбор: `python -m src.news_assistant ingest`
(или `--sources lenta.ru,rbc.ru`). В SQLite-таблице `news`: `url` (уникальный),
`rubric`, `title`, `text`, `published`, `day`, `source`, `category`,
`fetched_at`. Хранятся новости за последние N дней (по умолчанию 3), старое
удаляется.

Рубрика определяется по `category` из RSS через `CATEGORY_MAP` («Политика» →
`politics`, «Экономика и бизнес» → `economics`, «Технологии и медиа» →
`science`, ...). Незнакомая категория размечается нашей же нейросетью
(`classify_other`, порог уверенности 0.45), иначе остаётся `other`.
Политика объединяет рубрики `world`, `russia` (Lenta) и `politics`.

Текущее состояние базы (сбор за 3 дня): **1394 новости** за 18–20.12.2026 —
lenta.ru 743, kommersant.ru 421, tass.ru 100, rg.ru 99, rbc.ru 30.

### 8.2 Эмбеддинги и поиск

`src/embeddings.py`:

| Провайдер | Условие включения | Модель / размерность |
|-----------|-------------------|----------------------|
| `ollama:<model>` | `EMBED_PROVIDER=ollama` или локальный `LLM_BASE_URL` | `nomic-embed-text`, 768 |
| `hashing` | офлайн-фолбэк или `EMBED_PROVIDER=hashing` | feature hashing слов и биграмм, 512 |
| `tfidf` | если эмбеддер недоступен | `news_store.search_scored` |

Порядок работы `retrieve`: эмбеддинги (косинус ≥ порога или совпадение
ключевого слова) → TF-IDF (порог 0.05 + ключевое слово) → вхождение слов в
тексте. Порог: 0.3 для hashing, 0.45 для Ollama-модели. Индекс векторов
кэшируется в `models/embeddings.npz` (`python -m src.news_assistant embed`).
Если Ollama не запущена — автоматический откат на hashing, если недоступен и
он — на TF-IDF; RAG при этом продолжает работать. Переключатель для сравнения:
`ask --retriever tfidf`.

**Оценка на свежих новостях** (`scripts/eval_retrieval.py`, 11 запросов, top-6):

```
{eval_out.strip()}
```

### 8.3 Пять функций ассистента

| # | Функция (`src/rag.py`) | CLI | Что делает |
|---|------------------------|-----|------------|
| 1 | `answer_question(question)` | `ask "..."` | RAG-ответ на вопрос по новостям |
| 2 | `build_timeline(rubric, days)` | `timeline` | хронология событий по дням |
| 3 | `digest_by_topic(rubric, days)` | `digest` | дайджест по рубрике |
| 4 | `compare_topics(a, b)` | `compare a b` | сравнение двух рубрик по числу новостей |
| 5 | `get_stats(days)` | `stats` | сколько новостей: по рубрикам и источникам |

Также: `ingest_news()` (сбор, CLI `ingest`) и `build_embedding_index()`
(пересчёт эмбеддингов, CLI `embed`).

### 8.4 Логика ответа

```
вопрос → plan_question: рубрика (словарь RUBRIC_WORDS) + период (parse_period)
       → retrieve: эмбеддинги / TF-IDF / ключевые слова
       → _is_relevant: есть ли релевантный документ
       → ответ (LLM по контексту или детерминированная выжимка)
         либо честный отказ со списком возможностей
```

| Статус | Когда | Что отвечает |
|--------|-------|--------------|
| `ok` | найдены подходящие новости | ответ по контексту + источники |
| `no_data` | новостей за период/по теме нет | «Не могу ответить: ...» + доступные даты + что умеет ассистент |
| `low_relevance` | новости есть, но не по вопросу | то же |
| `out_of_scope` | вопрос не про новости | «это не новостной вопрос» + список возможностей (`CAPABILITIES`) |

Примеры:

```
$ python -m src.news_assistant ask "что там по спорту за три дня" --no-llm
{first_lines(ask_ok, 8)}

$ python -m src.news_assistant ask "какая завтра погода в Москве" --no-llm
{first_lines(ask_refuse, 6)}
```

### 8.5 Обоснование RAG

Факты хранятся в базе и подставляются в контекст языковой модели (RAG:
Retrieval-Augmented Generation), а не в веса классификатора. Плюсы: данные
обновляются без переобучения, ответ проверяем по ссылке-источнику. Минус:
нужен поиск и контекстное окно. Настраиваемая глубина (по умолчанию 3 дня)
задаётся в вопросе («за 7 дней», «за неделю», «вчера»).

---

## 9. Контроль качества

- **Тесты:** `python -m pytest tests -q` → **{n_passed} passed** (число подставляется
  в момент сборки отчёта скриптом `scripts/make_otchet.py`).
  Покрыто: `extract_json` и протокол агентов, ошибки инструментов, лимит
  итераций, составной запрос, битый JSON, LangGraph-граф; хранилище новостей
  (дедупликация, удаление старого, фильтры, статистика, поиск, сборка
  контекста); RAG-статусы, хронология, дайджест, сравнение, эмбеддинги
  (детерминизм, нормировка, порядок сходства, фолбэк), мульти-источники.
- **Офлайн-демо агентов:** `scripts/demo_offline.py` (MockLLM, без сети).
- **Генераторы документов:** `scripts/make_otchet.py`, `make_otchet_docx.py`,
  `make_screens.py`, `make_report.py`.
- **Известные особенности окружения:** предупреждение sklearn о версии
  при загрузке `vectorizer.joblib` (модель обучена на 1.9.x) на результат не
  влияет; Ollama должна быть запущена для ответов реальной LLM и
  `nomic-embed-text` — иначе ассистент отдаёт детерминированную выжимку и
  работает на hashing-эмбеддингах / TF-IDF.

---

## 10. Запуск

```powershell
# окружение (Python 3.12)
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# датасет (если нет data/news.csv)
python -m src.collect_data

# обучение (5 запусков MLflow, ≈3 минуты на CPU)
python -m src.train
mlflow ui --backend-store-uri sqlite:///mlflow.db

# сравнение с классикой
python -m src.baselines

# инференс и API
python -m src.predict "Учёные создали новый материал для аккумуляторов"
python -m src.api

# агенты
python scripts\\demo_offline.py
python -m src.run_agents "Определи тему новости «...» и найди похожие"

# новостной ассистент: сбор, индекс, вопросы, функции
python -m src.news_assistant ingest
python -m src.news_assistant embed
python -m src.news_assistant ask "что там по спорту за три дня"
python -m src.news_assistant timeline --rubric sport --days 3
python -m src.news_assistant digest --rubric science
python -m src.news_assistant compare sport science
python -m src.news_assistant stats

# тесты
python -m pytest tests -q
```

---

## 11. Ограничения и направления развития

| Ограничение | Следствие |
|-------------|-----------|
| 5 источников | повестка шире, но не весь рынок |
| окно в N дней | исторические вопросы не покрыты |
| 512-мерный hashing-фолбэк | не понимает синонимы уровня нейросетевых эмбеддингов |
| 8 рубрик + `other` | узкие темы ищутся только по тексту |
| локальная 7B LLM | иногда путает нумерацию источников |

Направления: `ollama pull nomic-embed-text` и `EMBED_PROVIDER=ollama`,
векторная БД (FAISS/Chroma), дедупликация сюжетов между СМИ, MLflow Tracing
для шагов агента, Docker + CI с прогоном тестов и обучения.

---

## Приложение А. Структура репозитория

```
Neuro/
├── data/            news.csv, raw/news_raw.csv, news.db
├── src/             config, collect_data, data, model, train, baselines,
│                    predict, api, news_store, embeddings, rag, news_assistant,
│                    tools, llm, agent_native, agent_json, agent_langgraph, run_agents
├── scripts/         demo_offline, eval_retrieval, make_otchet, make_otchet_docx,
│                    make_screens, make_report, start_all, stop_all
├── tests/           test_agents, test_news_store, test_rag
├── docs/            ARCHITECTURE, GUIDE, CHEATSHEET, NEWS_ASSISTANT, OLLAMA_SETUP,
│                    AGENT_DEMO, MLFLOW_UI_GUIDE, OTCHET_PROEKTA, REPORT.docx
├── models/          vectorizer.joblib, model.pt, labels.json, config.json, embeddings.npz
├── reports/         сводки, графики
├── mlflow.db        хранилище MLflow
├── requirements.txt
└── README.md
```

## Приложение Б. Ключевые файлы и их роль

| Файл | Назначение |
|------|------------|
| `src/config.py` | пути, рубрики, имена экспериментов и реестра |
| `src/collect_data.py` | сбор датасета из RSS |
| `src/data.py` | загрузка и стратифицированное разбиение |
| `src/model.py` | `TopicMLP`, обёртка `NewsTopicModel` для MLflow |
| `src/train.py` | 5 запусков, метрики, артефакты, Registry, Staging |
| `src/baselines.py` | сравнение с классикой |
| `src/api.py` | FastAPI над моделью из Registry |
| `src/news_store.py` | SQLite свежих новостей: 5 источников, поиск, статистика, хронология |
| `src/embeddings.py` | эмбеддинги (Ollama / hashing), векторный индекс |
| `src/rag.py` | RAG-ядро и пять функций ассистента |
| `src/news_assistant.py` | CLI ассистента |
| `src/tools.py` | инструменты агента и `run_tool` |
| `src/llm.py` | OpenAI-совместимый клиент и `MockLLM` |
| `src/agent_native.py`, `agent_json.py`, `agent_langgraph.py` | три реализации агента |

## Библиография

1. Scikit-learn: TF-IDF Vectorizer — https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
2. PyTorch: CrossEntropyLoss — https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
3. MLflow Model Registry — https://mlflow.org/docs/latest/ml/model-registry/
4. LangGraph — https://langchain-ai.github.io/langgraph/
5. FastAPI — https://fastapi.tiangolo.com/
6. Ollama — https://ollama.com/
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"written: {OUT} ({len(doc)} chars)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

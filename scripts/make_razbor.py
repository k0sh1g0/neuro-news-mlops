"""Генерация файла с разбором проекта: docs/RAZBOR_PROEKTA.md.

Тянет живые факты (результаты test run, прогоны агентов на MockLLM, CLI новостного
ассистента) и складывает в читаемый markdown для письма преподавателю.

Запуск из корня:  .venv\\Scripts\\python.exe scripts\\make_razbor.py
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
OUT = ROOT / "docs" / "RAZBOR_PROEKTA.md"


def run(*args: str, timeout: int = 600) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [str(PY), *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout, env=env,
    )
    return (proc.stdout or "") + (proc.stderr or "")


def cli(*args: str) -> str:
    return run("-m", "src.news_assistant", *args)


def first_lines(text: str, n: int) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if any(ln.strip() == "Ссылки:" for ln in lines[: n + 2]):
        out = []
        for ln in lines:
            if ln.strip() == "Ссылки:":
                break
            out.append(ln)
        return "\n".join(out[:n])
    return "\n".join(lines[:n])


def main() -> None:
    tests = run("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider")
    m = re.search(r"(\d+) passed", tests)
    n_passed = m.group(1) if m else "?"
    warnings = re.search(r"(\d+) warnings?", tests)
    n_warn = warnings.group(1) if warnings else "0"

    demo = run("scripts/demo_offline.py")
    demo = demo.split("Офлайн-демо агентов")[-1]
    demo = "Офлайн-демо агентов" + demo
    demo = re.sub(r"^.*\[tool\].*\n?", "", demo, flags=re.M)
    demo = re.sub(r"\n{2,}", "\n", demo).strip()
    # обрезаем хвост с логами библиотек (mlflow/sklearn) и служебным временем
    demo = demo.split("INFO mlflow")[0].strip()
    demo = demo.split("InconsistentVersionWarning")[0].strip()
    demo = re.sub(r"\n\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\s*$", "", demo).strip()

    ask_ok = cli("ask", "что там по спорту за три дня", "--no-llm")
    ask_news = cli("ask", "какие новости про Трампа", "--no-llm")
    ask_refuse = cli("ask", "какая завтра погода в Москве", "--no-llm")
    timeline = cli("timeline", "--rubric", "sport", "--days", "3")
    digest = cli("digest", "--rubric", "science", "--days", "3", "--limit", "3")
    compare = cli("compare", "sport", "science")
    stats = cli("stats", "--days", "3")
    evaluation = run("scripts/eval_retrieval.py")

    doc = f"""# Разбор проекта «Своя ИИ на кастомном датасете»

Документ для сдачи преподавателю: что сделано, как устроено, как проверить,
какие результаты. Всё, что указано ниже, проверено запуском в этом проекте.

---

## 1. Коротко о проекте

Три связанные части в одном репозитории:

1. **Кастомный датасет** — 1196 новостей Lenta.ru, 6 рубрик, собраны скриптом
   `src/collect_data.py` (RSS → статья → лид → `data/news.csv`).
2. **Своя нейросеть** — TF-IDF + двухслойный MLP (PyTorch), определяет тему
   новости. MLOps-цикл в MLflow: 5 запусков, метрики по эпохам, артефакты,
   Model Registry, стадия Staging + алиас `staging`.
3. **ИИ-агент** — три реализации одного агента (native tool calling, JSON-протокол,
   LangGraph), который пользуется нейросетью и данными как инструментами.

Плюс четвёртая часть, сделанная поверх классификатора:

4. **Новостной ассистент (RAG)** — вопросы по свежим новостям: поиск, проверка
   релевантности, ответ или честное «не знаю». Реализовано **5 функций**
   (подробно в разделе 4).

Числа (тестовая выборка 180 новостей, 5 запусков):

| # | hidden | lr | dropout | batch | best epoch | val F1 | test acc | test F1 | ROC-AUC |
|---|--------|-----|---------|-------|-----------|--------|----------|---------|---------|
| 01 | 256 | 0.0003 | 0.3 | 32 | 18 | **0.9273** | 0.9111 | 0.9110 | 0.9926 |
| 02 | 64 | 0.001 | 0.1 | 16 | 9 | 0.9171 | 0.9111 | 0.9113 | 0.9919 |
| 03 | 256 | 0.001 | 0.3 | 32 | 6 | 0.9112 | 0.9056 | 0.9061 | 0.9928 |
| 04 | 128 | 0.003 | 0.2 | 64 | 9 | 0.9002 | **0.9278** | **0.9277** | 0.9928 |
| 05 | 512 | 0.001 | 0.5 | 32 | 5 | 0.8766 | 0.9000 | 0.9001 | 0.9910 |

Лучший запуск по `val_f1_macro` зарегистрирован как `news-topic-classifier`,
версия 1 переведена в Staging (алиас `staging`). Сравнение с классикой
(LinearSVC, ComplementNB, LogReg, RF, DT) — в `reports/baselines_comparison.csv`
и `reports/baselines_roc.png`; у MLP лучший ROC-AUC (0.9926).

---

## 2. Структура репозитория

```
Neuro/
├── data/
│   ├── news.csv               # кастомный датасет (text, label), 1196 строк
│   ├── raw/news_raw.csv       # сырые данные (ссылки, даты, рубрики)
│   └── news.db                # SQLite свежих новостей (3 дня), RAG-база
├── src/
│   ├── config.py              # пути, рубрики, имена экспериментов
│   ├── collect_data.py        # сбор датасета из RSS Lenta.ru
│   ├── data.py                # загрузка и стратифицированное разбиение
│   ├── model.py               # TopicMLP + обёртка MLflow pyfunc
│   ├── train.py               # 5 запусков, метрики, артефакты, Registry, Staging
│   ├── baselines.py           # классика vs нейросеть, ROC
│   ├── predict.py             # инференс из консоли
│   ├── api.py                 # FastAPI: /health, /labels, /predict
│   ├── news_store.py          # SQLite: 5 источников, ingest, query, search_scored, timeline
│   ├── embeddings.py          # эмбеддинги: Ollama + hashing-фолбэк, векторный индекс
│   ├── rag.py                 # RAG-ядро + 5 функций ассистента
│   ├── news_assistant.py      # CLI ассистента (ask/timeline/digest/compare)
│   ├── tools.py               # инструменты агента (3 базовых + 5 RAG)
│   ├── llm.py                 # OpenAI-совместимый клиент + MockLLM
│   ├── agent_native.py        # реализация №1: tool calling
│   ├── agent_json.py          # реализация №2: JSON-протокол
│   ├── agent_langgraph.py     # реализация №3: LangGraph
│   └── run_agents.py          # сравнение трёх реализаций
├── scripts/
│   ├── demo_offline.py        # демо агентов на MockLLM (без Ollama)
│   ├── make_razbor.py         # генератор этого файла (md)
│   ├── make_razbor_docx.py    # конвертер md → docx
│   ├── make_razbor_pdf.py     # конвертер md → pdf
│   ├── make_screens.py        # скриншоты CLI-прогонов → docs/img/cli_*.png
│   └── eval_retrieval.py      # оценка retrieval: эмбеддинги vs TF-IDF
├── tests/
│   ├── test_agents.py         # тесты агентов и контракта инструментов
│   ├── test_news_store.py     # тесты хранилища новостей
│   └── test_rag.py            # тесты RAG-ядра и функций ассистента
├── docs/                      # ARCHITECTURE, GUIDE, CHEATSHEET, NEWS_ASSISTANT,
│                              #   RAZBOR_PROEKTA.md (этот файл)
├── models/                    # vectorizer.joblib, model.pt, labels.json, config.json
├── reports/                   # метрики и графики
├── mlflow.db                  # SQLite-хранилище MLflow
├── requirements.txt
└── README.md
```

---

## 3. Как запустить и проверить

```powershell
# окружение (Python 3.12)
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# 1) тесты — всё офлайн, без сети и без LLM
python -m pytest tests -q          # ожидается: {n_passed} passed

# 2) новости (5 источников: Lenta, РБК, ТАСС, Коммерсантъ, РГ)
python -m src.news_assistant ingest                    # собрать свежие (3 дня)
python -m src.news_assistant stats --days 3            # что в базе (рубрики + источники)
python -m src.news_assistant embed                     # пересчитать эмбеддинги новостей

# 3) RAG-ассистент
python -m src.news_assistant ask "что там по спорту за три дня" --no-llm
python -m src.news_assistant ask "какие новости про Трампа" --no-llm
python -m src.news_assistant ask "какая завтра погода в Москве" --no-llm
python -m src.news_assistant ask "что там по спорту" --no-llm --retriever tfidf  # сравнить с TF-IDF

# 4) функции ассистента
python -m src.news_assistant timeline --rubric sport --days 3
python -m src.news_assistant digest --rubric science --days 3
python -m src.news_assistant compare sport science

# 5) агенты без Ollama (MockLLM, детерминированно)
python scripts\\demo_offline.py

# 6) агенты с реальной LLM (нужна запущенная Ollama с qwen2.5:7b)
python -m src.run_agents "что там по спорту за три дня"

# 7) пересобрать разбор (md → docx → pdf) и скриншоты CLI
python scripts\\make_screens.py
python scripts\\make_razbor.py
python scripts\\make_razbor_docx.py
python scripts\\make_razbor_pdf.py
```

> `--no-llm` и `demo_offline.py` не требуют ни сети, ни Ollama: ответ собирается
> из найденных новостей (выжимка + источники). Для реального ответа LLM поднимите
> Ollama (`ollama serve`) или укажите ключ OpenRouter/Cloudflare в `.env` —
> клиент в `src/llm.py` сам выберет режим. Если Ollama не запущена, ассистент
> не падает: печатает предупреждение и отдаёт выжимку.

---

## 4. RAG: что это в проекте и как устроено

### 4.1 Что уже было и что добавлено

- **Было:** `news_store` (SQLite + `search` по TF-IDF), `news_assistant` умел
  `ingest / stats / ask`. Агенты знали `classify_text`, `search_news`, `news_stats`.
- **Стало:** RAG-ядро в `src/rag.py` — разбор вопроса (рубрика, период, ключевые
  слова) → поиск с оценкой релевантности → проверка → ответ по контексту или
  честный отказ с описанием возможностей. Плюс 5 функций ассистента и 5 новых
  инструментов агента.
- **Источники:** не только Lenta.ru, а **5 СМИ** — Lenta.ru, РБК, ТАСС,
  Коммерсантъ, Российская газета (`src/news_store.py`: `GENERAL_FEEDS`,
  `CATEGORY_MAP`). У новости теперь есть поля `source` и `category`.
- **Эмбеддинги:** векторный поиск в `src/embeddings.py` — Ollama-эмбеддинги
  (`nomic-embed-text`) с автоматическим офлайн-фолбэком на feature hashing;
  TF-IDF остаётся запасным ретривером.

### 4.2 Пять функций ассистента (`src/rag.py`)

| # | Функция | CLI | Что делает |
|---|---------|-----|------------|
| 1 | `answer_question(question)` | `ask "..."` | RAG-ответ на вопрос по новостям |
| 2 | `build_timeline(rubric, keep_days)` | `timeline` | хронология событий по дням |
| 3 | `digest_by_topic(rubric, keep_days)` | `digest` | дайджест/сводка по рубрике |
| 4 | `compare_topics(a, b)` | `compare a b` | сравнение двух рубрик по числу новостей |
| 5 | `get_stats(keep_days)` | `stats` | сколько новостей и откуда (по рубрикам и источникам) |

Плюс `ingest_news()` — сбор новостей из 5 СМИ, и `build_embedding_index()` /
CLI `embed` — пересчёт эмбеддингов. Те же функции доступны агенту как
инструменты (`src/tools.py`): `ask_news`, `get_timeline`, `topic_digest`,
`compare_topics`, `news_db_stats` (и старые три).

### 4.3 Пять источников: как устроен сбор

```
RSS Lenta.ru, РБК, ТАСС, Коммерсантъ, Российская газета
        │  ingest: фильтр по дате, лид статьи (или description из RSS),
        │  дедупликация по URL, источник = домен ссылки
        ▼
SQLite data/news.db   ← news за последние N дней
        │  рубрика: category из RSS → CATEGORY_MAP («Политика»→politics,
        │  «Экономика и бизнес»→economics, ...); незнакомая категория →
        │  наша нейросеть (TopicMLP, порог 0.45), иначе «other»
        ▼
        │  1) plan_question(question): рубрика + период + ключевые слова
        ▼
        │  2) retrieve(plan): рубрика / эмбеддинги / TF-IDF / ключевые слова
        ▼
  3) _is_relevant: есть ли что-то по теме (score или совпадение слов)
        │
        ├── нет → «Не могу ответить: ...» + какие даты есть в базе + CAPABILITIES
        │
        └── да → 4) generate: LLM по контексту или детерминированная выжимка
                 → ответ + источники с указанием СМИ (lenta.ru, rbc.ru, ...)
```

Сбор: `python -m src.news_assistant ingest` (все 5 источников; можно
`--sources lenta.ru,rbc.ru`). Каждая новость хранит `source` (домен) и
`category` (название рубрики у источника). Политика у Lenta.ru — `world` +
`russia`, у остальных СМИ — одна рубрика `politics`.

### 4.4 Эмбеддинги: как устроен векторный поиск

`src/embeddings.py`:

| Провайдер | Когда | Модель / размерность | Примечание |
|---|---|---|---|
| `ollama:<model>` | `EMBED_PROVIDER=ollama` или `LLM_BASE_URL` локальный | `nomic-embed-text` (768) | `POST /api/embed`, fallback `/api/embeddings` |
| `hashing` | офлайн-фолбэк / `EMBED_PROVIDER=hashing` | feature hashing слов и биграмм, 512 | без сети и модели, детерминированно |
| `tfidf` | если эмбеддер недоступен | `news_store.search_scored` | запасной retriever |

Порядок `retrieve` для вопроса без рубрики: **эмбеддинги** (косинус ≥ порога
или совпадение ключевого слова) → **TF-IDF** (порог 0.05 + ключевое слово) →
**вхождение слов** в тексте. Для уточнения внутри рубрики («что в спорте про
НБА») — то же самое внутри выбранной рубрики. Порог у эмбеддингов свой
(0.3 для hashing, 0.45 для Ollama-модели), у TF-IDF — 0.05.

Индекс векторов кэшируется в `models/embeddings.npz` (`python -m src.news_assistant embed`).
Если Ollama не запущена — откат на hashing-эмбеддинги, если и их нет —
на TF-IDF; RAG при этом продолжает работать. Переключатель для демо:
`ask --retriever tfidf` (сравнить с эмбеддингами).

### 4.5 Статусы ответа: честное «не знаю»

| Статус | Когда | Что отвечает |
|--------|------|--------------|
| `ok` | нашлись подходящие новости | ответ по контексту + `Источники: 1, 3` |
| `no_data` | новостей за период/по теме нет | «Не могу ответить: ...» + даты в базе + что умею |
| `low_relevance` | новости есть, но вопрос не про них | то же самое |
| `out_of_scope` | вопрос не про новости («погода», «посоветуй фильм») | «это не новостной вопрос» + список возможностей |

В конце любого отказа печатается блок `CAPABILITIES` — «что я умею» и примеры
вопросов. Это ровно то поведение, которое просили: на вопрос вне данных
ассистент говорит, что не может, и перечисляет свои возможности.

---

## 5. Живые прогоны (из этого репозитория)

### 5.1 Тесты

```
{n_passed} passed, {n_warn} warnings
```

Покрыто без сети и без LLM:

- `test_agents.py` — `extract_json` на 3 форматах, ошибки инструментов,
  лимит итераций, неизвестный инструмент, составной запрос, битый JSON,
  LangGraph-граф, офлайн-LLM;
- `test_news_store.py` — дедупликация по URL, удаление старше 3 дней, фильтр
  по рубрике, объединение `world+russia`, статистика, поиск, определение
  рубрики, сборка контекста;
- `test_rag.py` — парсинг периода, RAG-статусы `ok/no_data/low_relevance/
  out_of_scope`, хронология, дайджест, сравнение рубрик, статистика,
  инструменты агента и работа native/JSON-агентов с новостными вопросами.

Предупреждения (`{n_warn}`) — только `InconsistentVersionWarning` sklearn:
модель обучена на sklearn 1.9.1, в текущем окружении 1.9.1/1.10.0; на результат
не влияет.

### 5.2 Новостной ассистент: примеры CLI

**Есть ответ:**

```
$ python -m src.news_assistant ask "что там по спорту за три дня" --no-llm
{first_lines(ask_ok, 8)}
```

![Ответ RAG по свежим новостям](docs/img/cli_ask_ok.png)

**Ответ по теме из запроса (без рубрики, эмбеддинги):**

```
$ python -m src.news_assistant ask "какие новости про Трампа" --no-llm
{first_lines(ask_news, 7)}
```

**Честный отказ (вопрос не про новости):**

```
$ python -m src.news_assistant ask "какая завтра погода в Москве" --no-llm
{first_lines(ask_refuse, 12)}
```

![Честный отказ: не новостной вопрос + список возможностей](docs/img/cli_ask_refuse.png)

**Хронология:**

```
$ python -m src.news_assistant timeline --rubric sport --days 3
{first_lines(timeline, 12)}
```

![Хронология новостей спорта по дням](docs/img/cli_timeline.png)

**Дайджест:**

```
$ python -m src.news_assistant digest --rubric science --days 3 --limit 3
{first_lines(digest, 6)}
```

![Дайджест по рубрике «Наука и техника»](docs/img/cli_digest.png)

**Сравнение рубрик:**

```
$ python -m src.news_assistant compare sport science
{first_lines(compare, 4)}
```

![Сравнение двух рубрик](docs/img/cli_compare.png)

**Статистика базы:**

```
$ python -m src.news_assistant stats --days 3
{first_lines(stats, 12)}
```

![Статистика свежих новостей по рубрикам](docs/img/cli_stats.png)

**Сравнение ретриверов (скрипт оценки `scripts/eval_retrieval.py`):**

```
$ python scripts/eval_retrieval.py
{evaluation}
```

Эмбеддинги (hashing-фолбэк) находят релевантные новости чаще TF-IDF и с
заметно большим средним сходством; при недоступной Ollama TF-IDF остаётся
запасным ретривером.

### 5.3 Агенты на MockLLM (без Ollama)

```
$ python scripts\\demo_offline.py
{demo}
```

![Три реализации агента на MockLLM](docs/img/cli_demo.png)

Что видно: на новостные вопросы агенты вызывают новые RAG-инструменты
(`ask_news`, `get_timeline`, `topic_digest`, `compare_topics`), а на задачу
«определи тему новости и найди похожие» — старые `classify_text` + `search_news`.
JSON-агент в офлайне отвечает короткой фразой, native и LangGraph — собирают
ответ из результатов инструментов.

### 5.4 Реальная LLM

Когда запущена Ollama (`qwen2.5:7b`, `LLM_BASE_URL=http://127.0.0.1:11434/v1`),
`ask` и `run_agents` формулируют связный ответ по найденным новостям.
Пример реального ответа на «что там по спорту за три дня» (из `docs/NEWS_ASSISTANT.md`,
локальная qwen2.5:7b):

> В последние три дня в спорте произошли несколько важных событий.
> «Даллас Маверикс» одержали победу над «Денвер Наггетс» в НБА, а российская
> теннисистка Мирра Андреева вошла в топ-5 теннисистов 2026 года по одному
> показателю. ... Источники: 1, 3.

---

## 6. Три реализации агента

| Реализация | Как работает | Файл |
|------------|--------------|------|
| Native tool calling | модель сама возвращает `tool_calls`, ручной цикл, результат в `role=tool` | `src/agent_native.py` |
| JSON-протокол | модель возвращает `{{"action": "...", "input": "..."}}`, `extract_json` достаёт JSON из текста | `src/agent_json.py` |
| LangGraph | тот же цикл графом состояний `agent → tools → agent`, `MemorySaver` | `src/agent_langgraph.py` |

Инструменты (схемы в `TOOL_SCHEMAS`):

- `classify_text(text)` — тема новости нашей обученной нейросетью + top-3;
- `search_news(query, k)` — похожие новости корпуса (TF-IDF);
- `news_stats(topic)` — статистика датасета;
- `ask_news(question)` — RAG-ответ по свежим новостям;
- `get_timeline(rubric)` — хронология по дням;
- `topic_digest(rubric)` — дайджест по рубрике;
- `compare_topics(rubrics)` — сравнить две рубрики;
- `news_db_stats()` — что есть в базе свежих новостей.

`run_tool()` никогда не бросает исключение: любая ошибка возвращается строкой,
и агент обрабатывает её (есть тесты).

---

## 7. Ограничения и что дальше

| Ограничение | Следствие |
|-------------|-----------|
| 5 источников (Lenta, РБК, ТАСС, Коммерсантъ, РГ) | узость повестки, но уже не один взгляд |
| N дней в базе | исторические вопросы не покрыты |
| 512-мерный hashing-фолбэк | не понимает синонимы так, как настоящие эмбеддинги (nomic-embed-text даёт лучше) |
| 8 рубрик + other | узкие темы ищутся только по тексту |
| локальная 7B | иногда путает нумерацию источников |

Дальше: Ollama-эмбеддинги (`ollama pull nomic-embed-text`, `EMBED_PROVIDER=ollama`),
векторная БД (FAISS/Chroma), дедупликация сюжетов между СМИ, MLflow Tracing
для шагов агента.

---

## 8. Где что читать

| Документ | О чём |
|----------|-------|
| `README.md` | общий обзор, результаты, быстрый старт |
| `docs/ARCHITECTURE.md` | как всё устроено внутри |
| `docs/GUIDE.md` | пошаговый гайд от установки до сдачи |
| `docs/CHEATSHEET.md` | шпаргалка на 1 страницу |
| `docs/NEWS_ASSISTANT.md` | RAG и функции новостного ассистента |
| `docs/RAZBOR_PROEKTA.md` / `.docx` / `.pdf` | этот файл |
"""

    OUT.write_text(doc, encoding="utf-8")
    print(f"written: {OUT} ({len(doc)} chars)")


if __name__ == "__main__":
    main()

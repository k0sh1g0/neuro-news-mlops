# Полный гайд по проекту «Neuro»

Пошагово: что это, как запустить, как проверить и что показывать на защите.
Все команды — для PowerShell, из папки `C:\Users\Майтер\Documents\Neuro`.

---

## 0. Что это за проект

Две работы в одном репозитории.

**Задание 1 — своя нейросеть + MLOps.**
Собственный датасет русских новостей (6 рубрик), обученный с нуля классификатор
на PyTorch, пять запусков с разными гиперпараметрами в MLflow, реестр моделей,
версия в стадии Staging, REST API поверх модели.

**Задание 2 — ИИ-агент.**
Агент с тремя инструментами, реализованный тремя способами: native tool calling,
JSON-протокол и LangGraph. Своя нейросеть используется агентом как инструмент
`classify_text`.

Связка: `новость → своя модель → тема + уверенность → агент → ответ человеку`.

---

## 1. Что должно быть установлено

| Компонент | Версия | Зачем |
|---|---|---|
| Python | 3.11+ (стоит 3.13) | всё |
| PowerShell | 5.1+ | запуск |
| Свободное место | ~15 ГБ | torch, модели Ollama |
| RAM | 16 ГБ | Ollama 7B работает на грани |

Пакеты ставятся в `.venv` (уже создан). Список — `requirements.txt`:
torch (CPU), mlflow, scikit-learn, pandas, numpy, matplotlib, requests,
python-dotenv, openai, langgraph, pytest, dvc, fastapi, uvicorn.

---

## 2. Установка с нуля (если папку перенесли на другой компьютер)

```powershell
cd C:\Users\Майтер\Documents\Neuro

# виртуальное окружение
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# зависимости
pip install --upgrade pip
pip install -r requirements.txt

# конфиг LLM (не обязателен: без него включится MockLLM)
Copy-Item .env.example .env
```

Проверка, что всё встало:

```powershell
python -c "import torch, mlflow, sklearn, fastapi, langgraph; print(torch.__version__, mlflow.__version__)"
```

> Если PowerShell ругается на запуск скриптов активации:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` и подтвердить.

---

## 3. Быстрый старт: поднять всё одной командой

```powershell
cd C:\Users\Майтер\Documents\Neuro
powershell -ExecutionPolicy Bypass -File scripts\start_all.ps1
```

Скрипт последовательно поднимает три сервиса и ждёт, пока они ответят:

| Сервис | Адрес | Что это | Время старта |
|---|---|---|---|
| Ollama | http://127.0.0.1:11434 | локальная LLM для агента | 3–10 с |
| MLflow UI | http://localhost:5000 | просмотр экспериментов | 15–30 с |
| REST API | http://127.0.0.1:8000 | классификатор новостей | 30–120 с (холодный старт) |

Остановить всё:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop_all.ps1
```

Проверка вручную:

```powershell
curl.exe http://127.0.0.1:11434/api/version
curl.exe http://127.0.0.1:8000/health
curl.exe -o NUL -w "%{http_code}" http://localhost:5000
```

Ожидаемо: `{"version":"0.40.16"}`, `{"status":"ok",...}`, `200`.

---

## 4. Данные: кастомный датасет

### Что это

1196 новостей Lenta.ru, 6 сбалансированных классов:

| Класс | Примеры | Кол-во |
|---|---|---|
| sport | матчи, олимпиада, трансферы | 199 |
| science | исследования, космос, медицина | 200 |
| culture | кино, музыка, выставки | 199 |
| economics | ставка, курсы, компании | 200 |
| media | телевидение, интернет, издания | 198 |
| travel | туризм, направления, авиация | 200 |

Формат `data/news.csv`: `id, text, label`.
`text` = заголовок + первые два абзаца статьи, `label` = рубрика сайта.

Датасет **кастомный**: собран своим скриптом из открытых RSS, без готовых
разметок Kaggle/Hugging Face. Метка берётся из рубрики, поэтому ручная
разметка не нужна.

### Пересобрать

```powershell
python -m src.collect_data
```

- читает 8 RSS-потоков Lenta.ru (`sport`, `science`, `culture`, `economics`,
  `media`, `travel`, `world`, `russia`);
- по каждой ссылке скачивает страницу и вытаскивает `<p class="topic-body__content-text">`;
- чистит текст (пробелы, html, короткие обрывки < 40 символов), дедуплицирует;
- пишет `data/news.csv` и `data/raw/news_raw.csv`;
- занимает 10–15 минут (около 1400 сетевых запросов).

### Версионирование данных (DVC)

```powershell
dvc status                 # что изменилось
dvc add data/news.csv      # обновить хеш после пересбора
```

Файл `data/news.csv.dvc` хранит хеш и коммитится в git, сам CSV — нет.
Так данные версионируются отдельно от кода.

---

## 5. Обучение модели

```powershell
python -m src.train
```

Занимает **3–4 минуты** на CPU. Что происходит:

1. Загружается `data/news.csv`, делится стратифицированно 70/15/15
   (train/val/test) с фиксированным `random_state`.
2. Строится TF-IDF: слова 1–2-граммы, до 30 000 признаков, `min_df=2`,
   `sublinear_tf=True`. Векторизатор обучается **только на train**.
3. Для каждой из 5 конфигураций обучается `TopicMLP`
   (`Linear → ReLU → Dropout → Linear`, на выходе логиты, без softmax —
   `CrossEntropyLoss` сам применяет `log_softmax`).
4. Early stopping: patience 8 эпох по `val_f1_macro`, сохраняется состояние
   лучшей эпохи.
5. В каждом запуске MLflow логируются:
   - параметры (`lr`, `hidden`, `dropout`, `epochs`, `batch_size`, `weight_decay`,
     `max_features`, `ngram_range`, ...);
   - метрики по эпохам и итоговые (`test_acc`, `test_f1_macro`, `test_roc_auc_ovr`);
   - датасет (`mlflow.log_input` + `dataset/news.csv`);
   - артефакты `plots/roc_curve.png`, `plots/confusion_matrix.png`,
     `config.json`, `classification_report.txt`;
   - теги (`rank`, `dataset`, `model_type`, `best_model`).
6. Лучший запуск по `val_f1_macro` регистрируется как
   `news-topic-classifier`, версия переводится в **Staging** и получает
   алиас `staging`.

### Результаты

| # | hidden | lr | dropout | batch | лучшая эпоха | val F1 | test acc | test F1 | ROC-AUC |
|---|--------|-----|---------|-------|--------------|--------|----------|---------|---------|
| 01 | 256 | 0.0003 | 0.3 | 32 | 18 | **0.9273** | 0.9111 | 0.9110 | 0.9926 |
| 02 | 64  | 0.001  | 0.1 | 16 | 9  | 0.9171 | 0.9111 | 0.9113 | 0.9919 |
| 03 | 256 | 0.001  | 0.3 | 32 | 6  | 0.9112 | 0.9056 | 0.9061 | 0.9928 |
| 04 | 128 | 0.003  | 0.2 | 64 | 9  | 0.9002 | **0.9278** | **0.9277** | 0.9928 |
| 05 | 512 | 0.001  | 0.5 | 32 | 5  | 0.8766 | 0.9000 | 0.9001 | 0.9910 |

Победитель выбирается по валидации (честно, без подглядывания в тест).
Интересный факт для защиты: у запуска 04 тестовая точность выше, но
валидационная ниже — это нормальный разброс на маленьком тесте (180 примеров).

### Повторный перезапуск с нуля

```powershell
Remove-Item mlflow.db, mlartifacts -Recurse -Force   # стирает эксперименты
python -m src.train
```

### Сравнение с классикой

```powershell
python -m src.baselines
```

Обучает LogReg, LinearSVC, ComplementNB, DecisionTree, RandomForest и MLP,
пишет `reports/baselines_comparison.csv` и `reports/baselines_roc.png`.

| Модель | Accuracy | F1-macro | ROC-AUC |
|---|---|---|---|
| LinearSVC | 0.9167 | 0.9168 | 0.9899 |
| MLP (наша) | 0.9111 | 0.9110 | **0.9926** |
| ComplementNB | 0.9111 | 0.9104 | 0.9911 |
| LogisticRegression | 0.9000 | 0.9000 | 0.9899 |
| RandomForest | 0.8000 | 0.8033 | 0.9561 |
| DecisionTree | 0.5667 | 0.5628 | 0.7400 |

Вывод: нейросеть на 30k TF-IDF-признаках не проигрывает классике — лучший
ROC-AUC и второе место по accuracy.

---

## 6. MLflow UI: что смотреть

Открыть **http://localhost:5000** (именно `localhost`, не `127.0.0.1` — кеш).

Нужны только три пункта меню:

1. **Training runs** — 5 запусков, имена вида
   `01 | ЛУЧШИЙ val=0.9273 | lr=0.0003 | h=256 | drop=0.3`.
   Клик по заголовку `val_f1_macro` сортирует; первая строка — победитель.
2. Карточка запуска → `Parameters` / `Metrics` / `Artifacts`.
3. **Models** (в шапке) → `news-topic-classifier` → Version 1 → Stage = Staging.

Подробная экскурсия с чек-листом скриншотов: `docs/MLFLOW_UI_GUIDE.md`.

---

## 7. REST API над моделью

### Запуск

```powershell
python -m src.api --port 8000
```

Или через общий скрипт `scripts\start_all.ps1`. Модель тянется из реестра:
`models:/news-topic-classifier@staging`.

### Эндпоинты

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/health` | статус и какой URI модели загружен |
| GET | `/labels` | список классов |
| POST | `/predict` | тема + уверенность + top-3 |

### Примеры

```powershell
# здоровье
curl.exe http://127.0.0.1:8000/health

# один текст
curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"text": "Сборная России выиграла матч по хоккею"}'

# пачка текстов
curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"text": ["Центробанк повысил ставку", "Учёные открыли новую планету"]}'
```

Ответ:

```json
[{"label": "sport", "confidence": 0.8777,
  "top3": [{"label": "sport", "confidence": 0.8777},
           {"label": "culture", "confidence": 0.0332},
           {"label": "media", "confidence": 0.0265}]}]
```

Интерактивная документация: **http://127.0.0.1:8000/docs** (Swagger, можно
тыкать кнопкой Try it out).

### Другая версия модели

```powershell
$env:MODEL_URI="models:/news-topic-classifier/1"   # конкретная версия
$env:MODEL_URI="models:/news-topic-classifier@staging"
python -m src.api --port 8000
```

### Из консоли, без сервера

```powershell
python -m src.predict "Сборная России выиграла матч 3:1"
python -m src.predict "текст1" "текст2"          # несколько подряд
Get-Content news.txt | python -m src.predict -    # из файла
```

Вывод:

```
Текст: Сборная России по хоккею победила финнов со счётом 4:2
Тема:  sport — Спорт
Топ-3 (уверенность):
  sport      [###################.....] 78.66%
  culture    [##......................]  6.26%
  media      [#.......................]  4.59%
```

### Что модель умеет, а что нет (важно)

Это **классификатор, а не чат-бот**. Он не отвечает на вопросы и не ведёт
диалог — он относит текст к одной из шести рубрик и показывает вероятность.

| Запрос | Что произойдёт |
|---|---|
| «Сборная России победила в хоккее» | `sport`, 78% — верно |
| «Центробанк повысил ставку» | `economics`, ~60% — верно |
| «Как приготовить борщ?» | `media`, 27% — низкая уверенность = сигнал «это не новость» |
| «Почему небо голубое?» | какая-то рубрика с низкой уверенностью |

Правило: **уверенность ниже 50% означает «модель не уверена»**, а не «ответ
неправильный». Такой порог можно использовать в проде: ниже 50% — отправить
текст человеку или в другую модель.

Отвечать на вопросы естественным языком умеет **агент** (раздел 8): он
вызывает классификатор как инструмент и пересказывает результат словами.

---

## 8. Агент

### Инструменты

| Инструмент | Что делает | Реализация |
|---|---|---|
| `classify_text` | тема новости + уверенность + top-3 | своя обученная нейросеть |
| `search_news` | похожие новости по TF-IDF | локальный индекс датасета |
| `news_stats` | статистика по классам | pandas |

`run_tool` никогда не бросает исключение: ошибка возвращается строкой
(`{"error": "..."}`), чтобы агент мог её обработать и попробовать снова.

### Три реализации

```powershell
python -m src.run_agents --impl native     # tool calling через API
python -m src.run_agents --impl json       # JSON-протокол в промпте
python -m src.run_agents --impl langgraph  # граф состояний LangGraph
python -m src.run_agents                   # все три и сравнение
```

Свой запрос:

```powershell
python -m src.run_agents --impl json "Определи тему новости «Учёные создали аккумулятор» и найди похожие"
```

Флаги: `--impl`, `--max-iterations N`, `--quiet` (без пошагового лога).

### Какая LLM используется

Приоритет в `src/llm.py`:

1. есть `LLM_API_KEY` (или `OPENROUTER_API_KEY`) → любой OpenAI-совместимый API;
2. есть `LLM_BASE_URL` на localhost → локальная Ollama, ключ не нужен;
3. иначе → `MockLLM` (детерминированная заглушка, работает офлайн).

Текущий `.env`:

```ini
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen2.5:7b
LLM_TIMEOUT=900
```

Проверка связи: `python -m src.check_llm`.

### Что выбрать

| Ситуация | Реализация |
|---|---|
| GPT-4-класс, поддержка tools | `native` |
| локальная 7B на CPU | `json` |
| нужен граф с ветвлениями, память между запросами | `langgraph` |
| нет интернета / нет ключа | `json` + MockLLM или Ollama |

### Реальный прогон (qwen2.5:7b, CPU)

```
[json][step 1] raw='{"action": "classify_text", "input": "Учёные создали новый аккумулятор"}'
[json][step 2] raw='{"action": "search_news", "input": "аккумулятор"}'
[json][step 3] raw='{"action": "final", "answer": "Тема новости — наука, уверенность 45.57%, найдено 2 похожих материала."}'
```

Агент сам выбрал два разных инструмента и использовал результат первого
как аргумент для второго. Полные логи: `docs/AGENT_DEMO.md`.

---

## 9. Новостной ассистент: «что там по спорту за три дня»

Классификатор отвечает только «какая тема у этого текста». Чтобы отвечать на
вопросы словами, добавлен слой данных + RAG:

```powershell
python -m src.news_assistant ingest                        # собрать свежие новости
python -m src.news_assistant stats                         # что в базе
python -m src.news_assistant ask "что там по спорту за три дня"
python -m src.news_assistant ask "что в политике" --no-llm  # без LLM, выжимка
```

Устройство: RSS → SQLite (`data/news.db`, ровно 3 дня) → фильтр по рубрике или
TF-IDF поиск → контекст → LLM → ответ с номерами источников.

«Политика» = `world` + `russia` (в Lenta нет отдельной рубрики).
Запуск каждый день в 9:00 — через Планировщик задач Windows, рецепт в
`docs/NEWS_ASSISTANT.md`.

## 10. Ollama: локальная LLM

Если сервис не поднят — `scripts\start_all.ps1` или:

```powershell
Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList 'serve' -WindowStyle Hidden
```

Модели:

```powershell
ollama list        # qwen2.5:7b, deepseek-r1:7b
```

Почему не `ollama pull`: реестр Ollama блокируется провайдером
(`TLS handshake timeout`). Модели импортированы из GGUF с Hugging Face.
Полная инструкция: `docs/OLLAMA_SETUP.md`.

---

## 11. Тесты

```powershell
python -m pytest tests -q
```

17 тестов, ~9 секунд, LLM замокана (интернет не нужен). Покрыто:
`extract_json` на грязном ответе, ошибки инструментов, лимит итераций,
неизвестный инструмент, составной запрос, битый JSON, LangGraph, MockLLM.

---

## 12. Структура проекта

```
Neuro/
├── data/
│   ├── news.csv              # датасет 1196 строк
│   ├── news.csv.dvc          # его хеш для DVC
│   └── raw/news_raw.csv      # сырые данные со ссылками
├── src/
│   ├── config.py             # пути, рубрики, имена эксперимента и модели
│   ├── collect_data.py       # сбор датасета из RSS
│   ├── data.py               # загрузка, стратифицированное разбиение
│   ├── model.py              # TopicMLP + pyfunc-обёртка
│   ├── train.py              # 5 запусков, артефакты, Registry, Staging
│   ├── baselines.py          # классика vs нейросеть + ROC
│   ├── predict.py            # инференс из консоли
│   ├── api.py                # FastAPI
│   ├── news_store.py         # SQLite: новости за 3 дня
│   ├── news_assistant.py     # вопросы по свежим новостям (RAG)
│   ├── pretty_ui.py          # понятные имена запусков и теги
│   ├── fill_dataset.py       # наполнение evaluation-датасета news
│   ├── log_dataset.py        # бэкфилл датасета в старые запуски
│   ├── llm.py                # ChatAPILLM, MockLLM, strip_reasoning
│   ├── tools.py              # 3 инструмента, схемы, безопасный run_tool
│   ├── agent_native.py       # реализация 1
│   ├── agent_json.py         # реализация 2
│   ├── agent_langgraph.py    # реализация 3
│   ├── run_agents.py         # CLI сравнения
│   └── check_llm.py          # проверка связи с LLM
├── tests/test_agents.py      # 17 тестов
├── docs/
│   ├── ARCHITECTURE.md       # как всё устроено внутри
│   ├── GUIDE.md              # этот файл
│   ├── MLFLOW_UI_GUIDE.md    # экскурсия по UI + скриншоты
│   ├── OLLAMA_SETUP.md       # локальная LLM
│   └── AGENT_DEMO.md         # логи реальных прогонов
├── scripts/
│   ├── start_all.ps1         # поднять все сервисы
│   └── stop_all.ps1          # остановить
├── ollama/                   # Modelfile для локальных моделей
├── reports/                  # графики и сравнения (не в git)
├── mlflow.db                 # метаданные экспериментов
├── mlartifacts/              # файлы запусков
├── requirements.txt
├── .env.example
└── README.md
```

---

## 13. Шпаргалка

```powershell
# --- сервисы ---
powershell -ExecutionPolicy Bypass -File scripts\start_all.ps1
powershell -ExecutionPolicy Bypass -File scripts\stop_all.ps1

# --- данные ---
python -m src.collect_data
dvc add data/news.csv

# --- обучение ---
python -m src.train
python -m src.baselines
python -m src.pretty_ui

# --- просмотр ---
# MLflow UI:  http://localhost:5000
# Swagger:    http://127.0.0.1:8000/docs

# --- модель ---
python -m src.predict "текст новости"
python -c "import mlflow; m=mlflow.pyfunc.load_model('models:/news-topic-classifier@staging'); print(m.predict(['тест']))"

# --- агент ---
python -m src.check_llm
python -m src.run_agents --impl json "Определи тему новости «...» и найди похожие"

# --- новостной ассистент ---
python -m src.news_assistant ingest
python -m src.news_assistant ask "что там по спорту за три дня"

# --- тесты ---
python -m pytest tests -q
```

---

## 14. Проблемы и решения

| Симптом | Причина | Решение |
|---|---|---|
| `mlflow ui` «висит» в терминале | это сервер, он так и должен | Ctrl+C или запускать через `start_all.ps1` |
| UI не грузится, белый экран | Windows отдаёт .js как text/plain | ключ реестра для `.js` → `text/javascript`, открывать `localhost` |
| `Connection refused` на 8000 | API не дождались | cold start до 2 минут, смотреть `Get-NetTCPConnection -LocalPort 8000` |
| Кириллица в консоли — кракозябры | cp1251 | `$env:PYTHONIOENCODING="utf-8"` |
| `ollama pull` → TLS timeout | блокировка реестра | импорт GGUF, см. `docs/OLLAMA_SETUP.md` |
| Агент не вызывает инструменты | модель слабая / native не поддержан | `--impl json` |
| `Read timed out` от Ollama | CPU медленный | `LLM_TIMEOUT=900`, первая загрузка весов |
| Порт занят | старый процесс | `scripts\stop_all.ps1` |
| `mlflow.log_model` ошибка про `artifact_path` | MLflow 3 | используется `name=`, уже учтено в коде |

---

## 15. Чек-лист сдачи

**Задание 1**
- [ ] 5 запусков в MLflow, отсортированы по метрике
- [ ] в запусках заполнены параметры и метрики
- [ ] в артефактах: графики, `config.json`, `classification_report.txt`, `dataset/news.csv`
- [ ] у запусков есть теги
- [ ] в реестре `news-topic-classifier` версия 1 в **Staging**
- [ ] API отвечает `/predict`

**Задание 2**
- [ ] агент с 3 инструментами
- [ ] три реализации (native, json, langgraph)
- [ ] на составной запрос вызывает 2 инструмента, виден лог шагов
- [ ] финальный ответ корректен
- [ ] тесты проходят

**Скриншоты:** 5 штук по списку в `docs/MLFLOW_UI_GUIDE.md`.

---

## 16. Короткие ответы на защите

**Чем датасет кастомный?**
Собран своим скриптом из RSS Lenta.ru, разметка из рубрик сайта, а не скачан
готовым. 1196 сбалансированных примеров, 6 классов, версионируется DVC.

**Зачем MLflow?**
Воспроизводимость: для каждого запуска сохранены параметры, метрики, данные,
артефакты и модель; можно сравнить 5 конфигураций и вернуться к любой.

**Что такое Model Registry и Staging?**
Реестр — каталог версий модели. Staging — стадия «готова к проверке/деплою».
API грузит именно `@staging`, а не последнюю версию.

**Почему TF-IDF, а не трансформер?**
На 1200 примерах трансформер переобучается и требует GPU; TF-IDF + MLP даёт
0.91 accuracy и обучается за минуты. Для задания важна воспроизводимость
пайплайна, а не SOTA.

**Почему три реализации агента?**
Показать разницу протоколов: native короче и надёжнее с сильными моделями,
JSON работает с любой LLM, LangGraph даёт явный контроль цикла и памяти.

**Что если инструмент упадёт?**
`run_tool` возвращает строку с ошибкой вместо исключения; агент видит ошибку
и либо повторяет с другими аргументами, либо отвечает, что не смог.

**Как бороться с дрейфом данных?**
Мониторить распределение тем и уверенность модели; при падении качества —
пересобрать датасет, переобучить, зарегистрировать новую версию и перевести
в Production.

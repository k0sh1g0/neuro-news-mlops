# Экскурсия по MLflow UI: что нажимать и что показывать

Этот документ — для сдачи. Здесь только то, что реально нужно: куда кликнуть,
что увидеть и какой скриншот сделать.

---

## 1. Что это за сайт

MLflow UI — **локальный сайт-просмотрщик** экспериментов. Он не в интернете,
ничего «включать» в нём не нужно: он читает файл `mlflow.db` и папку
`mlartifacts/` в проекте и рисует то, что туда записал `src/train.py`.

- Адрес: **http://localhost:5000** (именно `localhost`, не `127.0.0.1` — браузер
  мог закешировать старый ответ).
- Если страница не открывается — сервер не запущен:

```powershell
cd C:\Users\Майтер\Documents\Neuro
Start-Process -FilePath "$PWD\.venv\Scripts\mlflow.exe" `
  -ArgumentList 'ui','--backend-store-uri','sqlite:///mlflow.db','--port','5000' -WindowStyle Hidden
```

- После любых изменений данных (например, `python -m src.pretty_ui`) нажми **F5**.
- Остановить сервер: `Get-NetTCPConnection -LocalPort 5000 -State Listen` →
  `Stop-Process -Id <PID> -Force`.

## 2. Левое меню: что из этого наше

В MLflow 3 меню длинное, потому что внутри ещё и функции для LLM-приложений.
Нам нужны **три пункта**:

| Пункт меню | Что это | Нужен нам? |
|---|---|---|
| **Training runs** | список запусков обучения: параметры, метрики, артефакты | ✅ главный экран |
| **Models** (в самом верху/слева, вне эксперимента) | реестр моделей и их версий | ✅ там Staging |
| **Datasets** | evaluation-датасеты для оценки LLM | ⚠️ только посмотреть `news` |
| Overview | сводка эксперимента | можно глянуть |
| Observability, Sessions, Evaluation, Review, Evaluation runs | трассировка и оценка LLM-приложений | ❌ пусто, не наше |
| Prompts & versions, Playground, Agent versions, MLflow Assistant | работа с промптами и чат-ассистент | ❌ не наше |

Если видишь пустую страницу в разделах из «❌» — это нормально, мы ими не
пользовались.

## 3. Главный экран: Training runs

Открой: `http://localhost:5000/#/experiments/1/runs`

Что видно:

- **5 строк** — пять запусков обучения. Имена уже переименованы в понятные:
  `01 | ЛУЧШИЙ val=0.9273 | lr=0.0003 | h=256 | drop=0.3`, `02 | val=0.9171 | ...` и т.д.
- Колонки: `val_f1_macro`, `test_acc`, `test_f1_macro`, `test_roc_auc_ovr`, длительность.
- **Сортировка:** клик по заголовку колонки `val_f1_macro`. Первая строка —
  победитель, тот самый запуск, чья модель попала в реестр.
- **Фильтр:** строка поиска сверху, например `tags.rank = "1"`.
- Клик по имени запуска открывает карточку (следующий раздел).

📸 **Скриншот №1 для сдачи:** таблица 5 запусков, отсортированная по метрике.

## 4. Карточка запуска

Внутри запуска сверху вкладки: **Overview / Parameters / Metrics / Artifacts / Traces**.

- **Overview** — сводка: значения метрик, теги (`best_model=true`, `dataset`,
  `model_type`, `rank`), входной датасет `lenta-news-v1`.
- **Parameters** — гиперпараметры: `lr`, `hidden`, `dropout`, `epochs`,
  `max_features`, `ngram_range`, `weight_decay`, `batch_size` и т.д.
- **Metrics** — графики по эпохам: `train_loss`, `val_loss`, `val_acc`,
  `val_f1_macro`. Видно, где сработал early stopping.
- **Artifacts** — файлы, которые сохранил код:
  - `dataset/news.csv` — сам датасет, приложенный к запуску;
  - `plots/roc_curve.png`, `plots/confusion_matrix.png` — графики;
  - `config.json` — конфиг запуска;
  - `classification_report.txt` — precision/recall/F1 по каждому классу.
- Модель в MLflow 3 хранится как **logged model**: ссылка на неё есть в карточке
  запуска (кнопка/блок Model), а не в списке артефактов.

📸 **Скриншот №2:** вкладка Artifacts с открытым `plots/confusion_matrix.png`.
📸 **Скриншот №3:** вкладка Metrics с кривой `val_f1_macro`.

## 5. Реестр моделей

Открой: `http://localhost:5000/#/models`

- Модель **`news-topic-classifier`** → внутри **Version 1**.
- У версии должно быть: **Stage = Staging**, алиас **`staging`**, ссылка на
  исходный запуск, метрики из этого запуска.
- Именно эту версию использует REST API: `models:/news-topic-classifier@staging`.

📸 **Скриншот №4:** страница версии 1 со Stage = Staging.

Проверить, что модель реально грузится:

```powershell
python -c "import mlflow; m=mlflow.pyfunc.load_model('models:/news-topic-classifier@staging'); print(m.predict(['Сборная России выиграла матч 3:1']))"
```

## 6. Датасет: два разных места (частая путаница)

| Где | Что | Наш проект |
|---|---|---|
| карточка запуска → Artifacts → `dataset/news.csv` | данные обучения конкретного запуска | 1196 строк в каждом из 5 запусков |
| вкладка **Datasets** в левом меню | evaluation-датасеты MLflow 3 (для оценки LLM) | датасет `news`, 1196 записей |

Пустая вкладка Datasets ничего не значит — обучающие данные лежат в запусках.
Датасет `news` заполняется командой `python -m src.fill_dataset`.

📸 **Скриншот №5:** вкладка Datasets с датасетом `news` и 1196 строками.

## 7. Чек-лист перед сдачей

- [ ] Training runs: 5 запусков, отсортированы по `val_f1_macro`, сверху «01 | ЛУЧШИЙ…»
- [ ] В карточке любого запуска заполнены Parameters и Metrics (не пусто)
- [ ] Artifacts: видны `dataset/news.csv`, `plots/`, `config.json`, `classification_report.txt`
- [ ] У запуска есть теги (`best_model`, `dataset`, `model_type`)
- [ ] Models → `news-topic-classifier` → Version 1 → **Staging**
- [ ] Datasets → `news` → 1196 записей
- [ ] API отвечает: http://127.0.0.1:8000/health → `{"status":"ok",...}`

## 8. Если что-то выглядит пустым

| Симптом | Причина | Что делать |
|---|---|---|
| Нет запусков | открыт другой эксперимент | сверху выбери `news-topic-classifier` |
| Пустые графики | не тот запуск / не та вкладка | открой `01 | ЛУЧШИЙ…` → Metrics |
| Нет модели в Artifacts | в MLflow 3 модель — отдельная сущность | смотри блок Model в карточке запуска или `#/models` |
| Datasets пустой | это evaluation-датасеты | нормально; `python -m src.fill_dataset` |
| Страница не обновляется | кеш браузера | Ctrl+F5, адрес `localhost:5000` |
| «400 Bad Request» на /api/2.0/... | открыт GET вместо POST | это нормально, эндпоинт только POST |

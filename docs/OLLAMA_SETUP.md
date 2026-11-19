# Ollama: локальная модель, офлайн

Пошагово, что сделано на этой машине и как повторить с нуля.

## Что стоит сейчас

| Компонент | Где | Версия |
|---|---|---|
| Ollama | `%LOCALAPPDATA%\Programs\Ollama\ollama.exe` (в PATH пользователя) | 0.40.16 |
| Модель для агента | `qwen2.5:7b` | 4.7 ГБ, Q4_K_M |
| Модель «на подумать» | `deepseek-r1:7b` | 4.7 ГБ, Q4_K_M |
| Сервер | `http://127.0.0.1:11434` | запускается `ollama serve` |

Проверка, что всё живо:

```powershell
curl.exe http://127.0.0.1:11434/api/version      # {"version":"0.40.16"}
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" list
```

Если сервер не отвечает — запустить в фоне:

```powershell
Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList 'serve' -WindowStyle Hidden
```

## Важно: почему не `ollama pull`

`registry.ollama.ai` из России отдаёт `TLS handshake timeout` и
`Connection was reset` — провайдер режет соединение. Поэтому модель скачивается
как GGUF с Hugging Face (он доступен) и импортируется локально.

## Установка с нуля

```powershell
# 1. Ollama без установщика и без UAC
curl.exe -L -o "$env:TEMP\ollama.zip" https://ollama.com/download/ollama-windows-amd64.zip
tar.exe -xf "$env:TEMP\ollama.zip" -C "$env:LOCALAPPDATA\Programs\Ollama"

# 2. Модель (~4.7 ГБ)
curl.exe -L -o "$env:TEMP\qwen.gguf" `
  "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"

# 3. Импорт под коротким именем
cd C:\Users\Майтер\Documents\Neuro
ollama create qwen2.5:7b -f ollama\Modelfile.qwen2.5-7b.gguf

# 4. Сервер + проверка
Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList 'serve' -WindowStyle Hidden
python -m src.check_llm
```

## Почему qwen2.5, а не deepseek-r1

DeepSeek R1 — модель рассуждений: перед ответом она пишет несколько сотен
токенов «размышлений». На CPU это 1.5–2 минуты на шаг, а в JSON-протоколе она
успевает «придумать» весь план сразу и ломает формат. Qwen2.5-7B-Instruct
отвечает по делу и держит JSON.

`deepseek-r1:7b` остался в системе — его можно использовать для объяснений,
просто поменяв `LLM_MODEL` в `.env`.

## Настройки в проекте

`.env`:

```ini
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen2.5:7b
LLM_TIMEOUT=900
```

- Ключ не нужен: `src/llm.py` распознаёт localhost и подставляет фиктивный.
- `LLM_TIMEOUT` увеличен, потому что CPU-инференс медленный (по умолчанию 600 с).
- Модели рассуждений: `strip_reasoning()` в `src/llm.py` вырезает блоки
  `...` из ответа, иначе JSON-парсер спотыкается.

## Запуск агента

```powershell
cd C:\Users\Майтер\Documents\Neuro
.\.venv\Scripts\Activate.ps1
python -m src.run_agents --impl json "Определи тему новости «Сборная России победила в матче по хоккею» и найди похожие новости"
```

Режим `json` обязателен: 7B-модели на CPU ненадёжно отдают native tool calls.

Ожидаемый лог (реальный прогон):

```
[json][step 1] raw='{"action": "classify_text", "input": "Сборная России победила в матче по хоккею"}'
[json][step 2] raw='{"action": "search_news", "input": "хоккей"}'
[json][step 3] raw='{"action": "final", "answer": "Спорт, вероятность 79.57%, найдено 2 похожих новости"}'
Шагов инструментов: 2 | время: 8.93 с
```

## Тайминги на этом железе

| Что | Время |
|---|---|
| Первый ответ после старта сервера (загрузка весов) | 10–20 с |
| Один шаг JSON-агента, qwen2.5:7b | 3–9 с |
| Один шаг JSON-агента, deepseek-r1:7b | 40–130 с |
| Полный прогон трёх реализаций | 1–3 мин (json) / 10+ мин (R1) |

## Если сломалось

| Симптом | Причина | Решение |
|---|---|---|
| `Connection was reset` при `ollama pull` | блокировка реестра | импорт GGUF, см. выше |
| `Read timed out` | модель думает дольше таймаута | `LLM_TIMEOUT=900` |
| `WinError 10061` | сервер Ollama упал | `ollama serve` заново |
| Агент отвечает без вызова инструментов | модель «додумала» ответ | режим `--impl json`, промпт уже запрещает final без инструментов |
| Ответ пустой, весь текст в `reasoning` | модель рассуждений | использовать `qwen2.5:7b` |

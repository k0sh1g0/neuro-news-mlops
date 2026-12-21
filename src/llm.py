"""Клиент LLM: любой OpenAI-совместимый шлюз + детерминированная заглушка.

Поддерживаются (см. .env.example):
  * OpenRouter — бесплатные модели с суффиксом `:free`;
  * Cloudflare Workers AI — бесплатный дневной лимит, DeepSeek R1 distill 32B;
  * Ollama — локальный DeepSeek, полностью офлайн;
  * любой другой OpenAI-совместимый endpoint.

Если ключа нет, включается MockLLM — он имитирует модель и позволяет
прогнать все три реализации агента офлайн.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# Модели рассуждений (DeepSeek R1, QwQ) заворачивают «мысли» в служебный тег.
_THINK = "thin" + "k"  # склейка, чтобы редактор не съел тег как разметку
THINK_OPEN = f"<{_THINK}>"
THINK_CLOSE = f"</{_THINK}>"
THINK_RE = re.compile(rf"(?is){re.escape(THINK_OPEN)}.*?{re.escape(THINK_CLOSE)}")


def strip_reasoning(text: str | None) -> str:
    """Убрать блоки размышлений, оставить только финальный ответ."""
    if not text:
        return ""
    cleaned = THINK_RE.sub("", text)
    if THINK_OPEN in cleaned:  # блок не закрыт — модель не успела дописать ответ
        cleaned = cleaned.split(THINK_OPEN, 1)[0]
    return cleaned.strip()


# Порядок предпочтения при автовыборе бесплатной модели.
PREFERRED_FAMILIES = ["deepseek", "qwen", "llama", "gpt-oss", "mistral", "gemma"]
CACHE_FILE_NAME = "llm_model.json"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def to_assistant_message(self) -> dict:
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        return message


class ChatAPILLM:
    """Обёртка над любым OpenAI-совместимым API (`/chat/completions`).

    Настройка через переменные окружения (в порядке приоритета):
      LLM_API_KEY   / OPENROUTER_API_KEY
      LLM_BASE_URL  / OPENROUTER_BASE_URL   (по умолчанию OpenRouter)
      LLM_MODEL     / OPENROUTER_MODEL      (по умолчанию — автовыбор бесплатной)
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENROUTER_BASE_URL")
            or DEFAULT_BASE_URL
        ).rstrip("/")
        self.is_local = any(host in self.base_url for host in LOCAL_HOSTS)
        self.api_key = (
            api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or ("ollama" if self.is_local else "")
        ).strip()
        if not self.api_key:
            raise RuntimeError(
                "Не задан ключ LLM. Укажите LLM_API_KEY (или OPENROUTER_API_KEY) в .env. "
                "Бесплатные варианты расписаны в .env.example."
            )
        self.timeout = timeout or int(os.getenv("LLM_TIMEOUT", "600"))
        self.model = (
            model
            or os.getenv("LLM_MODEL")
            or os.getenv("OPENROUTER_MODEL")
            or ""
        ).strip() or self._pick_free_model()

    # --- служебное ---
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "neuro-course-project",
        }

    def _pick_free_model(self) -> str:
        """Выбрать бесплатную модель из списка провайдера и закешировать выбор."""
        from .config import MODELS_DIR

        cache = MODELS_DIR / CACHE_FILE_NAME
        cache_key = self.base_url
        if cache.exists():
            try:
                cached = json.loads(cache.read_text(encoding="utf-8")).get(cache_key)
            except json.JSONDecodeError:
                cached = None
            if cached:
                return cached

        fallback = (
            "deepseek/deepseek-chat:free"
            if "openrouter" in self.base_url
            else "deepseek-r1:1.5b"
        )
        try:
            resp = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=30)
            resp.raise_for_status()
            models = resp.json().get("data", [])
        except Exception as exc:  # noqa: BLE001
            print(f"[llm] не удалось получить список моделей: {exc}", file=sys.stderr)
            return fallback

        def is_free(item: dict) -> bool:
            model_id = str(item.get("id", "")).lower()
            return ":free" in model_id or "free" in model_id

        candidates = [m for m in models if is_free(m)] or models

        def rank(item: dict) -> tuple[int, int]:
            model_id = str(item.get("id", "")).lower()
            family = next(
                (i for i, name in enumerate(PREFERRED_FAMILIES) if name in model_id),
                len(PREFERRED_FAMILIES),
            )
            supports_tools = 0 if "tools" in (item.get("supported_parameters") or []) else 1
            return (family, supports_tools)

        chosen = sorted(candidates, key=rank)[0]["id"] if candidates else fallback
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        existing: dict[str, str] = {}
        if cache.exists():
            try:
                existing = json.loads(cache.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = {}
        existing[cache_key] = chosen
        cache.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"[llm] выбрана модель: {chosen}", file=sys.stderr)
        return chosen

    # --- API ---
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code == 429:
            raise RuntimeError(
                f"{self.base_url}: лимит запросов (429). "
                f"{resp.text[:160]} — подождите или смените провайдера в .env."
            )
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"{self.base_url} вернул {resp.status_code}: {resp.text[:200]}. "
                "403 часто означает блокировку по региону (нужен VPN) или нет доступа к модели; "
                "401 — проверьте LLM_API_KEY."
            )
        if resp.status_code == 404:
            raise RuntimeError(
                f"{self.base_url}: модель '{self.model}' не найдена. "
                "Укажите LLM_MODEL вручную (список — GET /models)."
            )
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            raise RuntimeError(f"Ошибка провайдера: {data['error']}")

        choice = data["choices"][0]["message"]
        tool_calls = [
            ToolCall(
                id=call.get("id") or f"call_{i}",
                name=call["function"]["name"],
                arguments=_parse_arguments(call["function"].get("arguments")),
            )
            for i, call in enumerate(choice.get("tool_calls") or [])
        ]
        return LLMResponse(
            content=strip_reasoning(choice.get("content")), tool_calls=tool_calls
        )

    def ask(self, prompt: str, temperature: float = 0.2) -> str:
        response = self.chat([{"role": "user", "content": prompt}], temperature=temperature)
        return response.content or ""


def _parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"input": str(parsed)}
    except json.JSONDecodeError:
        return {"input": str(raw)}


class MockLLM:
    """Детерминированная «модель» для офлайн-демо и тестов.

    Реализует два протокола:
      * chat(messages, tools) — native tool calling;
      * ask(prompt) — JSON-подход.
    """

    def __init__(self, scenario: str = "auto") -> None:
        self.scenario = scenario

    # --- native ---
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.2) -> LLMResponse:  # noqa: ARG002
        user_text = next(
            (m["content"] for m in messages if m.get("role") == "user"), ""
        )
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        used = [m.get("name") or "" for m in tool_messages]

        if self.scenario == "loop_forever":
            return LLMResponse(tool_calls=[ToolCall("call_x", "search_news", {"query": "новости"})])

        if tools is None:
            return LLMResponse(content="Заглушка без инструментов")

        if not tool_messages:
            text = user_text.lower()
            news_markers = ("спорт", "наук", "политик", "эконом", "культур", "медиа", "путешеств",
                            "что там", "что нового", "хронолог", "дайджест", "сравн")
            # «Определи тему новости про спорт» — это классификация, а не новостной вопрос
            classify_markers = ("определи", "классифиц", "какая тема", "какой теме", "тему новости")
            if any(w in text for w in news_markers) and not any(w in text for w in classify_markers):
                if "хронолог" in text:
                    return LLMResponse(tool_calls=[ToolCall("call_1", "get_timeline", {"rubric": _rubric_from_text(text)})])
                if "дайджест" in text or "сводк" in text:
                    return LLMResponse(tool_calls=[ToolCall("call_1", "topic_digest", {"rubric": _rubric_from_text(text)})])
                if "сравн" in text:
                    return LLMResponse(tool_calls=[ToolCall("call_1", "compare_topics", {"rubrics": _two_rubrics(text)})])
                return LLMResponse(tool_calls=[ToolCall("call_1", "ask_news", {"question": user_text})])
            calls = [ToolCall("call_1", "classify_text", {"text": _news_text(user_text)})]
            if _needs_search(user_text):
                calls.append(ToolCall("call_2", "search_news", {"query": _query(user_text)}))
            return LLMResponse(tool_calls=calls)

        if "news_stats" not in used and _needs_stats(user_text):
            return LLMResponse(tool_calls=[ToolCall("call_3", "news_stats", {"topic": ""})])

        return LLMResponse(content=self._compose_answer(tool_messages))

    def _compose_answer(self, tool_messages: list[dict]) -> str:
        parts = []
        for message in tool_messages:
            name = message.get("name", "tool")
            content = message.get("content", "")
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                parts.append(f"{name}: {content}")
                continue
            if name == "classify_text" and "label" in data:
                parts.append(
                    f"Нейросеть определила тему «{data['label']}» "
                    f"(уверенность {data.get('confidence')})."
                )
            elif name == "search_news":
                results = data.get("results", [])
                parts.append(f"Найдено похожих материалов: {len(results)}.")
                for item in results[:2]:
                    parts.append(f"— [{item['label']}] {item['title'][:90]}")
            elif name == "news_stats":
                if "counts" in data:
                    parts.append(f"В базе {data['total']} новостей: {data['counts']}.")
                elif "count" in data:
                    parts.append(f"Тема {data['topic']}: {data['count']} новостей.")
            elif name == "ask_news":
                answer = str(data.get("answer", "")).strip()
                if data.get("status") == "ok":
                    parts.append(answer.split("Источники:")[0].strip())
                else:
                    parts.append(answer.splitlines()[0] if answer else "По этому вопросу новостей нет.")
            elif name == "get_timeline":
                groups = data.get("groups", [])
                if groups:
                    parts.append("Хронология: " + "; ".join(
                        f"{g['day']} — {g['count']} новостей" for g in groups))
                else:
                    parts.append("Новостей для хронологии нет.")
            elif name == "topic_digest":
                titles = data.get("titles", [])
                parts.append(f"Дайджест: {len(titles)} новостей" + (f", например «{titles[0]}»." if titles else "."))
            elif name == "compare_topics":
                counts = data.get("counts", {})
                parts.append("Сравнение рубрик: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ".")
            elif name == "news_db_stats":
                counts = data.get("counts", {})
                parts.append(f"В базе свежих новостей: {sum(counts.values())} ({counts}).")
        return " ".join(parts) or "Не удалось собрать ответ."

    # --- JSON-подход ---
    def ask(self, prompt: str, temperature: float = 0.2) -> str:  # noqa: ARG002
        if "Вопрос:" not in prompt and "Действие:" not in prompt:
            # Простой вопрос вне агентского протокола (например, src.check_llm).
            return "работает"
        question = _extract_tail_question(prompt)
        if self.scenario == "loop_forever":
            return json.dumps({"action": "search_news", "input": "новости"}, ensure_ascii=False)
        # 1) сырой вопрос: до перевода в нижний регистр и до «Доступные инструменты:»
        q = question
        ql = q.lower()
        # 2) новостной вопрос: срабатывает, если пользователь спросил про новости
        # (а не «определи тему новости ...»). Учитываем только сам вопрос,
        # а не SYSTEM_PROMPT с примером — иначе пример перебивает реальный вопрос.
        news_markers = ("спорт", "наук", "политик", "эконом", "культур", "медиа", "путешеств",
                        "что там", "что нового", "хронолог", "дайджест", "сравн")
        classify_markers = ("определи", "классифиц", "какая тема", "какой теме", "тему новости")
        is_news_question = (
            any(w in ql for w in news_markers) and not any(w in ql for w in classify_markers)
        )
        if is_news_question and "Действие:" not in prompt:
            text = ql
            if "хронолог" in text:
                return json.dumps({"action": "get_timeline", "input": _rubric_from_text(text)}, ensure_ascii=False)
            if "дайджест" in text or "сводк" in text:
                return json.dumps({"action": "topic_digest", "input": _rubric_from_text(text)}, ensure_ascii=False)
            if "сравн" in text:
                return json.dumps({"action": "compare_topics", "input": _two_rubrics(text)}, ensure_ascii=False)
            return json.dumps({"action": "ask_news", "input": q}, ensure_ascii=False)
        if "Действие:" not in prompt:
            return json.dumps({"action": "classify_text", "input": _news_text(q)},
                              ensure_ascii=False)
        if "Действие: classify_text" in prompt:
            # обычный сценарий classify_text → search_news (как раньше)
            if "Действие: search_news" not in prompt:
                return json.dumps({"action": "search_news", "input": _query(q)},
                                  ensure_ascii=False)
            label = _last_label(prompt)
            answer = "Нейросеть отнесла новость к теме «%s»." % label if label else "Готово."
            if "Действие: search_news" in prompt:
                answer += " В базе найдены похожие материалы."
            if "news_stats" in prompt or "Действие: news_stats" in prompt:
                answer += " Статистика по темам получена."
            return json.dumps({"action": "final", "answer": answer}, ensure_ascii=False)
        return json.dumps({"action": "final", "answer": _rag_short_answer(prompt)}, ensure_ascii=False)


def _needs_search(text: str) -> bool:
    markers = ("найди", "похож", "пример", "покажи", "подбер")
    return any(marker in text.lower() for marker in markers)


def _rag_short_answer(prompt: str) -> str:
    """Короткий ответ MockLLM по результатам RAG-инструмента в JSON-режиме."""
    if "Действие: get_timeline" in prompt:
        return "Хронология по дням получена."
    if "Действие: topic_digest" in prompt:
        return "Дайджест по рубрике получен."
    if "Действие: compare_topics" in prompt:
        return "Сравнение рубрик получено."
    if "Действие: ask_news" in prompt:
        return "Ответ по свежим новостям готов."
    if "Действие: news_stats" in prompt:
        return "Статистика по темам получена."
    return "Готово."


def _needs_stats(text: str) -> bool:
    markers = ("сколько", "статистик", "распределен", "количеств")
    return any(marker in text.lower() for marker in markers)


def _rubric_from_text(text: str) -> str:
    mapping = {
        "спорт": "sport", "наук": "science", "политик": "politics", "эконом": "economics",
        "культур": "culture", "медиа": "media", "путешеств": "travel",
    }
    for word, rubric in mapping.items():
        if word in text.lower():
            return rubric
    return ""


def _two_rubrics(text: str) -> str:
    mapping = {
        "спорт": "sport", "наук": "science", "политик": "politics", "эконом": "economics",
        "культур": "culture", "медиа": "media", "путешеств": "travel",
    }
    found = [rubric for word, rubric in mapping.items() if word in text.lower()]
    return " ".join(found[:2]) or "sport science"


def _query(text: str) -> str:
    cleaned = text.strip()
    for prefix in ("Найди похожие новости про", "Найди новости про", "Найди про"):
        if cleaned.lower().startswith(prefix.lower()):
            return cleaned[len(prefix):].strip(" .?")
    return cleaned[:120]


def _extract_question(prompt: str) -> str:
    if "Вопрос:" in prompt:
        tail = prompt.split("Вопрос:", 1)[1]
        return tail.split("\n", 1)[0].strip()
    return prompt.strip()[:200]


def _extract_tail_question(prompt: str) -> str:
    """Вопрос из хвоста промпта после последнего «Вопрос:» (может быть две строки:
    сам вопрос и «Доступные инструменты: ...»)."""
    tail = prompt.rsplit("Вопрос:", 1)[-1] if "Вопрос:" in prompt else prompt
    tail = tail.lstrip()
    for end in ("\nДоступные инструменты:", "\nДействие:", "\n"):
        if end in tail:
            tail = tail.split(end, 1)[0]
    return tail.strip()


def _extract_system(prompt: str) -> str:
    """Часть промпта до «Вопрос:» — там system-инструкция с примером.

    Вопрос нужно брать из ПОСЛЕДНЕГО блока «Вопрос:», иначе пример из
    SYSTEM_PROMPT («Определи тему новости про хоккей...») перебивает реальный.
    """
    if "Вопрос:" not in prompt:
        return ""
    return prompt.split("Вопрос:", 1)[0]


def _news_text(question: str) -> str:
    """Достать цитату новости из вопроса в кавычках «...», иначе — весь вопрос."""
    match = re.search(r"«([^»]{10,})»", question)
    return match.group(1).strip() if match else question


def _last_label(prompt: str) -> str | None:
    matches = re.findall(r'"label":\s*"([^"]+)"', prompt)
    return matches[-1] if matches else None


def get_llm(model: str | None = None):
    """Вернуть реальный клиент, если есть ключ (или локальный Ollama), иначе заглушку."""
    base_url = (os.getenv("LLM_BASE_URL") or os.getenv("OPENROUTER_BASE_URL") or "").strip()
    has_key = bool(
        os.getenv("LLM_API_KEY", "").strip() or os.getenv("OPENROUTER_API_KEY", "").strip()
    )
    is_local = any(host in base_url for host in LOCAL_HOSTS)
    if has_key or is_local:
        return ChatAPILLM(model=model)
    print(
        "[llm] ключа нет — используется MockLLM (офлайн-демо). "
        "Бесплатные провайдеры DeepSeek — в .env.example.",
        file=sys.stderr,
    )
    return MockLLM()
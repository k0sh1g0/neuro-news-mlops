"""Клиент LLM: OpenRouter (бесплатные модели) и детерминированная заглушка.

Бесплатные модели OpenRouter имеют суффикс `:free`. Ключ выдаётся бесплатно
на https://openrouter.ai/keys. Если ключа нет, включается MockLLM — он
имитирует модель и позволяет прогнать все три реализации агента офлайн.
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
# Порядок предпочтения при автовыборе бесплатной модели с tool calling.
PREFERRED_FAMILIES = ["deepseek", "qwen", "llama", "gpt-oss", "mistral", "gemma"]
CACHE_FILE_NAME = "free_model.json"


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


class OpenRouterLLM:
    """Обёртка над OpenAI-совместимым API OpenRouter."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError(
                "Не задан OPENROUTER_API_KEY. Скопируйте .env.example в .env и вставьте ключ "
                "с https://openrouter.ai/keys"
            )
        self.base_url = (base_url or os.getenv("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.model = model or os.getenv("OPENROUTER_MODEL", "").strip() or self._pick_free_model()

    # --- служебное ---
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "neuro-course-project",
        }

    def _pick_free_model(self) -> str:
        """Выбрать первую бесплатную модель с поддержкой tools."""
        from .config import MODELS_DIR

        cache = MODELS_DIR / CACHE_FILE_NAME
        if cache.exists():
            cached = json.loads(cache.read_text(encoding="utf-8")).get("model")
            if cached:
                return cached

        try:
            resp = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=30)
            resp.raise_for_status()
            models = resp.json().get("data", [])
        except Exception as exc:  # noqa: BLE001
            print(f"[llm] не удалось получить список моделей: {exc}", file=sys.stderr)
            return "deepseek/deepseek-chat:free"

        free_with_tools = [
            m for m in models
            if str(m.get("id", "")).endswith(":free")
            and "tools" in (m.get("supported_parameters") or [])
        ]
        if not free_with_tools:
            free_with_tools = [m for m in models if str(m.get("id", "")).endswith(":free")]

        def rank(model: dict) -> int:
            model_id = str(model.get("id", "")).lower()
            for index, family in enumerate(PREFERRED_FAMILIES):
                if family in model_id:
                    return index
            return len(PREFERRED_FAMILIES)

        chosen = sorted(free_with_tools, key=rank)[0]["id"] if free_with_tools else "deepseek/deepseek-chat:free"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"model": chosen}), encoding="utf-8")
        print(f"[llm] выбрана бесплатная модель: {chosen}", file=sys.stderr)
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
            raise RuntimeError("OpenRouter: лимит запросов бесплатной модели. Подождите и повторите.")
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"OpenRouter вернул {resp.status_code}: {resp.text[:200]}. "
                "403 обычно означает блокировку по региону — включите VPN "
                "(например, Hiddify) и повторите; 401 — проверьте OPENROUTER_API_KEY."
            )
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            raise RuntimeError(f"OpenRouter error: {data['error']}")

        choice = data["choices"][0]["message"]
        tool_calls = [
            ToolCall(
                id=call.get("id") or f"call_{i}",
                name=call["function"]["name"],
                arguments=_parse_arguments(call["function"].get("arguments")),
            )
            for i, call in enumerate(choice.get("tool_calls") or [])
        ]
        return LLMResponse(content=choice.get("content"), tool_calls=tool_calls)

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
        return " ".join(parts) or "Не удалось собрать ответ."

    # --- JSON-подход ---
    def ask(self, prompt: str, temperature: float = 0.2) -> str:  # noqa: ARG002
        question = _extract_question(prompt)
        if self.scenario == "loop_forever":
            return json.dumps({"action": "search_news", "input": "новости"}, ensure_ascii=False)
        if "Действие:" not in prompt:
            return json.dumps({"action": "classify_text", "input": _news_text(question)},
                              ensure_ascii=False)
        if "Действие: classify_text" in prompt and "Действие: search_news" not in prompt:
            return json.dumps({"action": "search_news", "input": _query(question)},
                              ensure_ascii=False)
        label = _last_label(prompt)
        answer = "Нейросеть отнесла новость к теме «%s»." % label if label else "Готово."
        if "Действие: search_news" in prompt:
            answer += " В базе найдены похожие материалы."
        if "news_stats" in prompt or "Действие: news_stats" in prompt:
            answer += " Статистика по темам получена."
        return json.dumps({"action": "final", "answer": answer}, ensure_ascii=False)


def _needs_search(text: str) -> bool:
    markers = ("найди", "похож", "пример", "покажи", "подбер")
    return any(marker in text.lower() for marker in markers)


def _needs_stats(text: str) -> bool:
    markers = ("сколько", "статистик", "распределен", "количеств")
    return any(marker in text.lower() for marker in markers)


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


def _news_text(question: str) -> str:
    """Достать цитату новости из вопроса в кавычках «...», иначе — весь вопрос."""
    match = re.search(r"«([^»]{10,})»", question)
    return match.group(1).strip() if match else question


def _last_label(prompt: str) -> str | None:
    matches = re.findall(r'"label":\s*"([^"]+)"', prompt)
    return matches[-1] if matches else None


def get_llm(model: str | None = None):
    """Вернуть реальный клиент, если есть ключ, иначе заглушку."""
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        return OpenRouterLLM(model=model)
    print(
        "[llm] OPENROUTER_API_KEY не найден — используется MockLLM (офлайн-демо).",
        file=sys.stderr,
    )
    return MockLLM()
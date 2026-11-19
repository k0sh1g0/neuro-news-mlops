"""Юнит-тесты: агенты с замоканной LLM и контракт инструментов."""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent_json import extract_json, run_agent_json  # noqa: E402
from src.agent_langgraph import run_agent_langgraph  # noqa: E402
from src.agent_native import run_agent_native  # noqa: E402
from src.llm import LLMResponse, MockLLM, ToolCall  # noqa: E402
from src.tools import run_tool, run_tool_json  # noqa: E402

HAS_MODEL = os.path.exists(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "model.pt")
)
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="артефакты модели не обучены")


# --- extract_json ---

@pytest.mark.parametrize(
    "raw",
    [
        '{"action": "final", "answer": "ok"}',
        'Вот ответ: {"action": "final", "answer": "ok"}',
        '```json\n{"action": "final", "answer": "ok"}\n```',
    ],
)
def test_extract_json_variants(raw):
    assert extract_json(raw)["answer"] == "ok"


def test_extract_json_raises_on_garbage():
    with pytest.raises(ValueError):
        extract_json("Тут нет JSON")


# --- run_tool ---

def test_run_tool_unknown_returns_string_not_exception():
    result = run_tool("no_such_tool", {}, verbose=False)
    assert "неизвестный инструмент" in result


@needs_model
def test_run_tool_bad_arguments_returns_error_string():
    result = run_tool("classify_text", {"wrong": 1}, verbose=False)
    assert result.startswith("Ошибка")


@needs_model
def test_run_tool_json_maps_input_field():
    result = run_tool_json("news_stats", "")
    assert json.loads(result)["total"] > 0


# --- native агент ---

def test_native_agent_no_tool_calls_returns_content():
    class OneShotLLM:
        def chat(self, messages, tools=None):
            return LLMResponse(content="готово")

    result = run_agent_native("вопрос", llm=OneShotLLM(), verbose=False)
    assert result["answer"] == "готово"
    assert result["steps"] == []


def test_native_agent_respects_iteration_limit():
    class LoopingLLM:
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[ToolCall("c", "news_stats", {})])

    result = run_agent_native("вопрос", max_iterations=2, llm=LoopingLLM(), verbose=False)
    assert "Не удалось получить ответ" in result["answer"]
    assert len(result["steps"]) == 2


def test_native_agent_unknown_tool_is_fed_back_to_llm():
    class BadToolLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(tool_calls=[ToolCall("c1", "hack_the_planet", {})])
            tool_msg = [m for m in messages if m.get("role") == "tool"][0]
            return LLMResponse(content=f"получил: {tool_msg['content'][:30]}")

    llm = BadToolLLM()
    result = run_agent_native("вопрос", llm=llm, verbose=False)
    assert "неизвестный инструмент" in result["steps"][0]["result"]
    assert result["answer"].startswith("получил:")


@needs_model
def test_native_agent_composite_query_uses_two_tools():
    result = run_agent_native(
        "Определи тему новости «Сборная России победила в хоккейном матче» и найди похожие новости.",
        llm=MockLLM(),
        verbose=False,
    )
    assert {step["tool"] for step in result["steps"]} >= {"classify_text", "search_news"}
    assert result["answer"]


# --- json агент ---

def test_json_agent_extracts_final_answer():
    class FinalLLM:
        def ask(self, prompt, temperature=0.2):
            return '```json\n{"action":"final","answer":"ответ"}\n```'

    result = run_agent_json("вопрос", llm=FinalLLM(), verbose=False)
    assert result["answer"] == "ответ"
    assert result["implementation"] == "json"


def test_json_agent_survives_broken_json():
    class BrokenThenFinal:
        def __init__(self):
            self.n = 0

        def ask(self, prompt, temperature=0.2):
            self.n += 1
            if self.n == 1:
                return "простите, я не понял"
            return '{"action":"final","answer":"исправился"}'

    result = run_agent_json("вопрос", llm=BrokenThenFinal(), verbose=False)
    assert result["answer"] == "исправился"


def test_json_agent_respects_max_steps():
    result = run_agent_json("вопрос", max_steps=2, llm=MockLLM(scenario="loop_forever"),
                            verbose=False)
    assert len(result["steps"]) == 2


# --- langgraph агент ---

def test_langgraph_agent_single_step():
    class OneShotLLM:
        def chat(self, messages, tools=None):
            return LLMResponse(content="всё готово")

    result = run_agent_langgraph("вопрос", llm=OneShotLLM(), verbose=False)
    assert result["answer"] == "всё готово"
    assert result["implementation"] == "langgraph"


@needs_model
def test_langgraph_agent_composite_query():
    result = run_agent_langgraph(
        "Определи тему новости «Учёные создали новый аккумулятор» и найди похожие новости.",
        llm=MockLLM(),
        verbose=False,
    )
    assert len(result["steps"]) >= 2
    assert result["answer"]


def test_langgraph_agent_unknown_tool_does_not_crash():
    class BadToolLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, tools=None):
            self.n += 1
            if self.n == 1:
                return LLMResponse(tool_calls=[ToolCall("c1", "nope", {})])
            return LLMResponse(content="обработал ошибку")

    result = run_agent_langgraph("вопрос", llm=BadToolLLM(), verbose=False)
    assert result["answer"] == "обработал ошибку"

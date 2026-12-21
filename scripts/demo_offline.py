"""Офлайн-демо агентов на MockLLM (без Ollama) — для отчёта преподавателю.

Запуск (из корня проекта):
    .venv\\Scripts\\python.exe scripts\\demo_offline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent_json import run_agent_json  # noqa: E402
from src.agent_langgraph import run_agent_langgraph  # noqa: E402
from src.agent_native import run_agent_native  # noqa: E402
from src.llm import MockLLM  # noqa: E402

QUESTIONS = [
    "что там по спорту за три дня",
    "расскажи хронологию спорта",
    "сделай дайджест по науке",
    "сравни спорт и науку",
    "Определи тему новости «Сборная России победила в хоккейном матче» и найди похожие новости.",
]

IMPLS = [
    ("native", run_agent_native),
    ("json", run_agent_json),
    ("langgraph", run_agent_langgraph),
]


def main() -> None:
    print("Офлайн-демо агентов (MockLLM, без сети и без Ollama)\n")
    for question in QUESTIONS:
        print(f"Вопрос: {question}")
        for name, fn in IMPLS:
            result = fn(question, llm=MockLLM(), verbose=False)
            tools = [step["tool"] for step in result["steps"]]
            answer = result["answer"].replace("\n", " ")[:200]
            print(f"  [{name:9s}] tools={tools}")
            print(f"              answer={answer}")
        print()


if __name__ == "__main__":
    main()

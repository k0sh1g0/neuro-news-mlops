"""CLI: прогнать все три реализации агента и сравнить.

Примеры:
    python -m src.run_agents
    python -m src.run_agents "Определи тему новости про хоккей и найди похожие"
    python -m src.run_agents --impl json "..."
"""
from __future__ import annotations

import argparse
import json
import time

from .agent_json import run_agent_json
from .agent_langgraph import run_agent_langgraph
from .agent_native import run_agent_native

DEFAULT_QUESTION = (
    "Определи, к какой теме относится новость "
    "«Ученые создали новый материал для аккумуляторов электромобилей», "
    "и найди похожие новости. Сколько всего новостей в базе?"
)

RUNNERS = {
    "native": run_agent_native,
    "json": run_agent_json,
    "langgraph": run_agent_langgraph,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение трёх реализаций агента")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--impl", choices=[*RUNNERS, "all"], default="all")
    args = parser.parse_args()

    implementations = list(RUNNERS) if args.impl == "all" else [args.impl]
    report = {}
    for name in implementations:
        print(f"\n{'=' * 70}\nРеализация: {name}\n{'=' * 70}")
        started = time.perf_counter()
        try:
            result = RUNNERS[name](args.question)
        except Exception as exc:  # noqa: BLE001 - сравнение не должно падать целиком
            print(f"Ошибка: {exc}")
            elapsed = time.perf_counter() - started
            report[name] = {
                "answer": f"Ошибка: {exc}",
                "steps": [],
                "implementation": name,
                "elapsed_sec": round(elapsed, 2),
            }
            continue
        elapsed = time.perf_counter() - started
        print(f"\nОтвет: {result['answer']}")
        print(f"Шагов инструментов: {len(result['steps'])} | время: {elapsed:.2f} с")
        report[name] = {**result, "elapsed_sec": round(elapsed, 2)}

    print("\n=== Сводка ===")
    for name, result in report.items():
        print(f"{name:10s} | tools={len(result['steps'])} | {result['elapsed_sec']:6.2f} с")
        print(f"           {result['answer'][:150]}")
    print(json.dumps(report, ensure_ascii=False, indent=2)[:400])


if __name__ == "__main__":
    main()

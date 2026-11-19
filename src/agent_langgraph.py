"""Реализация №3: агент на фреймворке LangGraph.

Тот же цикл, но оркестрацию (состояние, условные переходы, лимит шагов)
делает граф, а не ручной for-цикл.
"""
from __future__ import annotations

import json
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .agent_native import SYSTEM_PROMPT
from .llm import get_llm
from .tools import TOOL_SCHEMAS, run_tool


def _append(left: list, right: list) -> list:
    return (left or []) + (right or [])


class AgentState(TypedDict):
    messages: Annotated[list[dict], _append]
    steps: Annotated[list[dict], _append]
    iterations: int


def build_graph(llm=None, max_iterations: int = 6, verbose: bool = True):
    llm = llm or get_llm()

    def agent_node(state: AgentState) -> dict:
        response = llm.chat(state["messages"], tools=TOOL_SCHEMAS)
        iterations = state.get("iterations", 0) + 1
        if response.tool_calls and verbose:
            for call in response.tool_calls:
                print(f"[langgraph][step {iterations}] tool={call.name} args={call.arguments}")
        elif verbose:
            print(f"[langgraph][step {iterations}] финальный ответ")
        return {
            "messages": [response.to_assistant_message()],
            "iterations": iterations,
        }

    def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        outputs, steps = [], []
        for call in last.get("tool_calls", []):
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"] or "{}")
            result = run_tool(name, args, verbose=verbose)
            outputs.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": name,
                    "content": result,
                }
            )
            steps.append({"step": state.get("iterations", 0), "tool": name,
                          "args": args, "result": result})
        return {"messages": outputs, "steps": steps}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if last.get("tool_calls") and state.get("iterations", 0) < max_iterations:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=MemorySaver())


def run_agent_langgraph(
    user_query: str,
    max_iterations: int = 6,
    llm=None,
    verbose: bool = True,
) -> dict[str, Any]:
    app = build_graph(llm=llm, max_iterations=max_iterations, verbose=verbose)
    initial: AgentState = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ],
        "steps": [],
        "iterations": 0,
    }
    final_state = app.invoke(
        initial,
        config={"configurable": {"thread_id": "demo"}, "recursion_limit": 2 * max_iterations + 2},
    )
    answer = final_state["messages"][-1].get("content") or "Модель не дала ответ."
    return {
        "answer": answer,
        "steps": final_state.get("steps", []),
        "implementation": "langgraph",
    }


if __name__ == "__main__":
    question = "Определи тему новости «Сборная России победила в матче по хоккею» и найди похожие новости."
    print(json.dumps(run_agent_langgraph(question), ensure_ascii=False, indent=2))

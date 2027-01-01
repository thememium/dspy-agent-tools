"""Shared DSPy 3.5+ ReAct script helpers for tests."""

from __future__ import annotations

from typing import Any


def react_call(
    name: str, args: dict[str, Any] | None = None, thought: str | None = None
) -> dict[str, Any]:
    """One ReAct turn that calls a user tool."""
    return {
        "next_thought": thought or name,
        "tool_calls": {"tool_calls": [{"name": name, "args": args or {}}]},
    }


def react_submit(**outputs: Any) -> dict[str, Any]:
    """One ReAct turn that submits the final outputs."""
    return {
        "next_thought": "done",
        "tool_calls": {"tool_calls": [{"name": "submit", "args": outputs}]},
    }


def tool_values(prediction: Any) -> list[Any]:
    """Tool results recorded in a ReAct prediction's history."""
    values: list[Any] = []
    for event in prediction.history.messages:
        group = event.get("tool_calls")
        if not group:
            continue
        results = {
            result.call_id: result
            for result in group.tool_call_results.tool_call_results
        }
        for call in group.tool_calls:
            if call.name != "submit" and call.id in results:
                values.append(results[call.id].value)
    return values

"""Rebuild tools around the sandbox call path."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..spec import spec_of
from ..utils.dspy import sync_tool_class

if TYPE_CHECKING:
    from dspy import Tool


def _proxied(tool: Tool, name: str, invoke: Any, original: Any) -> Tool:
    """Rebuild ``tool`` around ``invoke`` while keeping its public schema."""

    async def call(**kwargs: Any) -> Any:
        return await invoke(original, kwargs, name)

    vars(call)["__tool_spec__"] = spec_of(tool)
    Tool = sync_tool_class()
    args = tool.args if isinstance(tool.args, dict) else {}
    arg_types = tool.arg_types if isinstance(tool.arg_types, dict) else {}
    arg_desc = tool.arg_desc if isinstance(tool.arg_desc, dict) else None
    return Tool(
        func=call,
        name=name,
        desc=tool.desc,
        args=args,
        arg_types=arg_types,
        arg_desc=arg_desc,
    )
